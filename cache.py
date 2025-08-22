import argparse
import os
import sys
from typing import Any, List
from concurrent.futures import ThreadPoolExecutor, Future
from tqdm import tqdm
from accelerate import Accelerator
import torch
sys.path.append(os.path.dirname(__file__))
from library import train_util, sdxl_train_util, config_util, model_util
from library.strategy_base import LatentsCachingStrategy
from library.train_util import ImageInfo
from library.config_util import SubsetConfig, DatasetConfig
logger = train_util.logger

def load_image(image_path, alpha_mask):
    try:
        image = train_util.load_image_with_alpha(image_path, alpha_mask)
        return image
    except Exception as e:
        logger.error(f"Could not load image: {image_path}, error: {e}")
        return None

class LatentCacher:
    def __init__(self, args):
        self.args = args
        self.train_dataset: train_util.TrainSubset = None

        logger.info("Building dataset configuration from command line arguments...")

        subset = SubsetConfig(image_dir=args.train_data_dir)
        config = DatasetConfig(
            subsets=[subset], 
            resolution=tuple(map(int, args.resolution.split(',')))
        )
        
        logger.info("Preparing dataset...")
        # SdxlFineTuningDataset 期望一个配置对象的列表
        self.dataset = sdxl_train_util.SdxlFineTuningDataset(
            [config],  # <--- 传递一个列表
            tokenizer1=None,
            tokenizer2=None,
            max_token_length=225,
            resolution=config.resolution,
            debug_dataset=False
        )

    def cache_latents(self):
        accelerator = Accelerator(
            gradient_accumulation_steps=1,
            mixed_precision="no", 
            log_with=None,
            project_dir=None,
        )

        logger.info(f"Preparing VAE... from {self.args.vae}")
        vae = model_util.load_vae(self.args.vae, "bf16") 
        vae.to(accelerator.device)
        vae.eval()
        
        logger.info("Caching latents with a highly optimized strategy.")
        caching_strategy = LatentsCachingStrategy(
            cache_to_disk=True, 
            batch_size=self.args.vae_batch_size,
            skip_existing=True,
        )
        
        image_infos = list(self.dataset.image_data.values())
        image_infos.sort(key=lambda info: info.bucket_reso[0] * info.bucket_reso[1])

        class Condition:
            def __init__(self, reso, flip_aug, alpha_mask, random_crop):
                self.reso = reso
                self.flip_aug = flip_aug
                self.alpha_mask = alpha_mask
                self.random_crop = random_crop

            def __eq__(self, other):
                return (
                    self.reso == other.reso
                    and self.flip_aug == other.flip_aug
                    and self.alpha_mask == other.alpha_mask
                    and self.random_crop == other.random_crop
                )

        num_processes = accelerator.num_processes
        process_index = accelerator.process_index

        def submit_batch(batch, cond):
            if not batch: return
            for info in batch:
                if info.image is not None and isinstance(info.image, Future):
                    loaded_image = info.image.result()
                    if loaded_image is None: continue
                    info.image = loaded_image
            
            valid_batch = [info for info in batch if info.image is not None]
            if not valid_batch: return

            with torch.no_grad():
                caching_strategy.cache_batch_latents(vae, valid_batch, cond.flip_aug, cond.alpha_mask, cond.random_crop)
            
            for info in batch: info.image = None
        
        max_workers = os.cpu_count() or 4
        max_workers = max(1, max_workers // num_processes)
        executor = ThreadPoolExecutor(max_workers)

        disk_cache_to_skip = set()
        logger.info(f"[Process {process_index}] Pre-checking for existing valid disk caches...")
        my_image_infos = [info for i, info in enumerate(image_infos) if i % num_processes == process_index]

        if my_image_infos:
            expected_cache_paths = [caching_strategy.get_latents_npz_path(info.absolute_path, info.image_size) for info in my_image_infos]
            
            def check_cache_validity(args):
                path, info = args
                subset = self.dataset.image_to_subset[info.image_key]
                if caching_strategy.is_disk_cached_latents_expected(info.bucket_reso, path, subset.flip_aug, subset.alpha_mask):
                    return path
                return None

            check_args = zip(expected_cache_paths, my_image_infos)
            with ThreadPoolExecutor(max_workers=max_workers) as check_executor:
                for valid_cache_path in tqdm(check_executor.map(check_cache_validity, check_args), total=len(my_image_infos), desc=f"Checking caches (GPU {process_index})"):
                    if valid_cache_path: disk_cache_to_skip.add(valid_cache_path)
            
            logger.info(f"[Process {process_index}] Found {len(disk_cache_to_skip)} valid caches to skip.")

        batch: List[ImageInfo] = []
        current_condition = None

        try:
            logger.info(f"[Process {process_index}] Grouping and caching latents for remaining images...")
            for i, info in enumerate(tqdm(image_infos, desc=f"Processing images (GPU {process_index})")):
                if i % num_processes != process_index: continue
                
                info.latents_npz = caching_strategy.get_latents_npz_path(info.absolute_path, info.image_size)
                if info.latents_npz in disk_cache_to_skip: continue

                subset = self.dataset.image_to_subset[info.image_key]
                condition = Condition(info.bucket_reso, subset.flip_aug, subset.alpha_mask, subset.random_crop)

                if current_condition is not None and current_condition != condition:
                    submit_batch(batch, current_condition)
                    batch = []

                current_condition = condition
                batch.append(info)
                if info.image is None:
                    info.image = executor.submit(load_image, info.absolute_path, condition.alpha_mask)

                if len(batch) >= caching_strategy.batch_size:
                    submit_batch(batch, current_condition)
                    batch = []
                    current_condition = None

            if len(batch) > 0:
                submit_batch(batch, current_condition)
        finally:
            executor.shutdown()
            accelerator.wait_for_everyone()
            logger.info(f"[Process {process_index}] Latent caching process finished.")

def main(args):
    cacher = LatentCacher(args)
    cacher.cache_latents()
    logger.info("All done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--train_data_dir", type=str, default="/dataset/windsing/200w", help="Path to the directory containing training images")
    parser.add_argument("--resolution", type=str, default="1024,1024", help="Resolution of the images for bucketing, given as 'width,height'")
    
    parser.add_argument("--vae", type=str, required=True, help="Path to the VAE model file")
    parser.add_argument("--vae_batch_size", type=int, default=8, help="Batch size for VAE encoding")
    
    args = parser.parse_args()
    
    main(args)