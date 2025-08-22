import tarfile
import os
import io
from typing import Dict, List, Optional, Tuple, Union
from PIL import Image
import numpy as np
import json
import logging
from tqdm import tqdm

try:
    import torch
except ImportError:
    torch = None

logger = logging.getLogger(__name__)


class TarImageReader:
    
    def __init__(self, tar_path: str):
        self.tar_path = tar_path
        self.tar_file = None
        self._image_index = {}
        self._metadata_cache = {}
        self._build_index()
    
    def _build_index(self):
        """构建 tar 文件内容索引"""
        logger.info(f"Building index for tar file: {self.tar_path}")
        
        image_count = 0
        text_count = 0
        
        with tarfile.open(self.tar_path, 'r') as tar:
            for member in tar.getmembers():
                if member.isfile():
                    # 检查是否为图像文件
                    if self._is_image_file(member.name):
                        self._image_index[member.name] = {
                            'offset': member.offset_data,
                            'size': member.size,
                            'name': member.name
                        }
                        image_count += 1
                    # 也索引文本文件（标题等）
                    elif self._is_text_file(member.name):
                        self._image_index[member.name] = {
                            'offset': member.offset_data,
                            'size': member.size,
                            'name': member.name
                        }
                        text_count += 1
        
        logger.info(f"Found {image_count} images and {text_count} text files in tar file")
    
    def _is_image_file(self, filename: str) -> bool:
        """检查文件是否为支持的图像格式"""
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
        return any(filename.lower().endswith(ext) for ext in extensions)
    
    def _is_text_file(self, filename: str) -> bool:
        """检查文件是否为文本文件（标题文件等）"""
        extensions = {'.txt', '.caption', '.cap'}
        return any(filename.lower().endswith(ext) for ext in extensions)
    
    def get_image_paths(self) -> List[str]:
        """获取所有图像路径列表"""
        return [path for path in self._image_index.keys() if self._is_image_file(path)]
    
    def read_image(self, image_path: str, alpha: bool = False) -> np.ndarray:
        """
        从 tar 文件中读取指定图像
        
        Args:
            image_path: tar 文件内的图像路径
            alpha: 是否保留 alpha 通道
            
        Returns:
            numpy.ndarray: 图像数组
        """
        if image_path not in self._image_index:
            raise FileNotFoundError(f"Image not found in tar: {image_path}")
        
        info = self._image_index[image_path]
        
        # 打开 tar 文件并定位到特定位置
        with open(self.tar_path, 'rb') as f:
            f.seek(info['offset'])
            image_data = f.read(info['size'])
        
        # 使用 PIL 读取图像数据
        try:
            with Image.open(io.BytesIO(image_data)) as image:
                if alpha:
                    if image.mode != "RGBA":
                        image = image.convert("RGBA")
                else:
                    if image.mode != "RGB":
                        image = image.convert("RGB")
                
                img = np.array(image, np.uint8)
                return img
        except Exception as e:
            logger.error(f"Error loading image from tar: {image_path}, error: {e}")
            raise e
    
    def get_image_size(self, image_path: str) -> Tuple[int, int]:
        """
        获取图像尺寸（不完全加载图像）
        
        Args:
            image_path: tar 文件内的图像路径
            
        Returns:
            Tuple[int, int]: (width, height)
        """
        if image_path in self._metadata_cache:
            return self._metadata_cache[image_path]['size']
        
        if image_path not in self._image_index:
            raise FileNotFoundError(f"Image not found in tar: {image_path}")
        
        info = self._image_index[image_path]
        
        # 尝试多种策略来获取图像尺寸
        size = None
        
        # 策略1: 先尝试小头部，失败再增加 (优化性能)
        header_sizes = [1024, 4096, 16384, 32768]  # 逐步增加头部大小
        
        for header_size in header_sizes:
            try:
                with open(self.tar_path, 'rb') as f:
                    f.seek(info['offset'])
                    actual_size = min(header_size, info['size'])
                    header_data = f.read(actual_size)
                
                with Image.open(io.BytesIO(header_data)) as image:
                    size = image.size
                    break  # 成功则跳出循环
            except Exception:
                if header_size >= info['size']:
                    break
                continue
        if size is None:
            try:
                import imagesize
                with open(self.tar_path, 'rb') as f:
                    f.seek(info['offset'])
                    # 只读取足够的数据用于 imagesize
                    data = f.read(min(4096, info['size']))
                
                temp_file = io.BytesIO(data)
                size = imagesize.get(temp_file)
                if size == (-1, -1) or size[0] <= 0:
                    raise ValueError("imagesize failed")
            except:
                logger.debug(f"Falling back to full image read for size: {image_path}")
                img = self.read_image(image_path)
                size = (img.shape[1], img.shape[0])  # PIL 格式是 (width, height)
        
        if size:
            self._metadata_cache[image_path] = {'size': size}
            return size
        else:
            raise ValueError(f"Failed to get image size for: {image_path}")
    
    def get_images_sizes_batch(self, image_paths: List[str], show_progress: bool = True) -> List[Tuple[int, int]]:
        """
        批量获取图像尺寸，优化性能
        
        Args:
            image_paths: 图像路径列表
            show_progress: 是否显示进度条
            
        Returns:
            List[Tuple[int, int]]: 尺寸列表
        """
        sizes = []
        
        # 创建进度条
        iterator = tqdm(image_paths, desc="get image sizes from tar") if show_progress else image_paths
        
        # 预读取策略：批量读取文件头部
        try:
            with open(self.tar_path, 'rb') as f:
                for image_path in iterator:
                    try:
                        if image_path in self._metadata_cache:
                            sizes.append(self._metadata_cache[image_path]['size'])
                            continue
                        
                        if image_path not in self._image_index:
                            logger.warning(f"Image not found in tar: {image_path}")
                            sizes.append((512, 512))  # 默认尺寸
                            continue
                        
                        info = self._image_index[image_path]
                        
                        # 快速头部读取
                        f.seek(info['offset'])
                        header_data = f.read(min(32768, info['size']))
                        
                        try:
                            with Image.open(io.BytesIO(header_data)) as image:
                                size = image.size
                                self._metadata_cache[image_path] = {'size': size}
                                sizes.append(size)
                        except:
                            # 如果失败，使用默认尺寸，避免阻塞
                            logger.debug(f"Using default size for problematic image: {image_path}")
                            sizes.append((512, 512))
                            
                    except Exception as e:
                        logger.warning(f"Error processing {image_path}: {e}")
                        sizes.append((512, 512))
        
        except Exception as e:
            logger.error(f"Error in batch size reading: {e}")
            # 回退到单个处理
            sizes = []
            for image_path in image_paths:
                try:
                    sizes.append(self.get_image_size(image_path))
                except:
                    sizes.append((512, 512))
        
        return sizes
    
    def read_caption(self, image_path: str, caption_extensions: List[str] = ['.txt', '.caption']) -> Optional[str]:
        """
        读取图像对应的标题文件
        
        Args:
            image_path: 图像路径
            caption_extensions: 标题文件扩展名列表
            
        Returns:
            Optional[str]: 标题内容，如果没找到则返回 None
        """
        base_name = os.path.splitext(image_path)[0]
        
        for ext in caption_extensions:
            caption_path = base_name + ext
            if caption_path in self._image_index:
                info = self._image_index[caption_path]
                
                with open(self.tar_path, 'rb') as f:
                    f.seek(info['offset'])
                    caption_data = f.read(info['size'])
                
                try:
                    return caption_data.decode('utf-8').strip()
                except UnicodeDecodeError:
                    logger.warning(f"Failed to decode caption file: {caption_path}")
                    continue
        
        return None
    
    def close(self):
        """关闭资源"""
        if self.tar_file:
            self.tar_file.close()
            self.tar_file = None
