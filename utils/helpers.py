# utils/helpers.py
import base64
import os

def image_to_base64(image_path):
    """将图片转换为base64编码"""
    try:
        if os.path.exists(image_path):
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        else:
            print(f"图片文件不存在: {image_path}")
            return None
    except Exception as e:
        print(f"图片转换错误: {e}")
        return None