#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试脚本用于测试 aio-reward-server 的 Flask 应用
"""

import requests
import pickle
import io
from PIL import Image
import numpy as np
import time

# 服务器配置
SERVER_URL = "http://10.0.67.157:12341"

def create_test_image(width=256, height=256, color=(255, 0, 0)):
    """创建一个测试图片"""
    # 创建一个纯色图片
    img_array = np.full((height, width, 3), color, dtype=np.uint8)
    img = Image.fromarray(img_array)
    
    # 转换为JPEG字节
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='JPEG')
    img_bytes.seek(0)
    return img_bytes.getvalue()

def test_server_basic():
    """基本功能测试"""
    print("=== 基本功能测试 ===")
    
    # 创建测试数据
    test_images = []
    prompts = []
    
    # 生成64组测试数据
    colors = [
        (255, 0, 0),    # 红色
        (0, 255, 0),    # 绿色
        (0, 0, 255),    # 蓝色
        (255, 255, 0),  # 黄色
    ]
    
    descriptions = [
        "一张小狗的照片",
        "一张猫咪的照片",
        "一张风景照片",
        "一张人物照片"
    ]
    
    for _ in range(16):  # 循环16次，每次添加4个任务，总共64个
        for color, desc in zip(colors, descriptions):
            test_images.append(create_test_image(color=color))
            prompts.append(desc)
    # 准备请求数据
    data = {
        "images": test_images,
        "prompts": prompts
    }
    
    try:
        # 发送请求
        print(f"发送请求到 {SERVER_URL}...")
        start_time = time.time()
        
        response = requests.post(
            SERVER_URL,
            data=pickle.dumps(data),
            headers={'Content-Type': 'application/octet-stream'},
            timeout=60
        )
        
        end_time = time.time()
        print(f"请求耗时: {end_time - start_time:.2f} 秒")
        
        if response.status_code == 200:
            # 解析响应
            result = pickle.loads(response.content)
            print("✅ 请求成功!")
            print(f"返回的分数: {result['scores']}")
            
            # 验证结果
            scores = result['scores']
            if len(scores) == len(test_images):
                print("✅ 返回的分数数量正确")
                for i, score in enumerate(scores):
                    if 0 <= score <= 1:
                        print(f"✅ 图片 {i+1} 分数有效: {score:.4f}")
                    else:
                        print(f"❌ 图片 {i+1} 分数无效: {score}")
            else:
                print(f"❌ 返回的分数数量不正确，期望 {len(test_images)}，实际 {len(scores)}")
                
        else:
            print(f"❌ 请求失败，状态码: {response.status_code}")
            print(f"错误信息: {response.text}")
            
    except requests.exceptions.ConnectionError:
        print("❌ 连接失败，请确保服务器正在运行")
    except requests.exceptions.Timeout:
        print("❌ 请求超时")
    except Exception as e:
        print(f"❌ 发生错误: {str(e)}")

def test_server_empty_request():
    """测试空请求"""
    print("\n=== 空请求测试 ===")
    
    try:
        data = {
            "images": [],
            "meta_datas": []
        }
        
        response = requests.post(
            SERVER_URL,
            data=pickle.dumps(data),
            headers={'Content-Type': 'application/octet-stream'},
            timeout=30
        )
        
        if response.status_code == 200:
            result = pickle.loads(response.content)
            print("✅ 空请求处理成功")
            print(f"返回的分数: {result['scores']}")
        else:
            print(f"❌ 空请求失败，状态码: {response.status_code}")
            
    except Exception as e:
        print(f"❌ 空请求测试失败: {str(e)}")

def test_server_invalid_data():
    """测试无效数据"""
    print("\n=== 无效数据测试 ===")
    
    try:
        # 发送无效的pickle数据
        response = requests.post(
            SERVER_URL,
            data=b"invalid data",
            headers={'Content-Type': 'application/octet-stream'},
            timeout=30
        )
        
        if response.status_code == 500:
            print("✅ 无效数据正确返回500错误")
        else:
            print(f"❌ 无效数据处理异常，状态码: {response.status_code}")
            
    except Exception as e:
        print(f"❌ 无效数据测试失败: {str(e)}")

def check_server_status():
    """检查服务器状态"""
    print("=== 检查服务器状态 ===")
    
    try:
        # 尝试连接服务器
        response = requests.get(SERVER_URL, timeout=5)
        print(f"服务器响应状态码: {response.status_code}")
        return True
    except requests.exceptions.ConnectionError as e:
        print(f"❌ 无法连接到服务器，请确保服务器正在运行: {str(e)}")
        
        print(f"请运行: python {'/mnt/data/lzj/codes/Edit-R1/aio-reward-server/app.py'}")
        return False
    except Exception as e:
        print(f"❌ 检查服务器状态时发生错误: {str(e)}")
        return False

def main():
    """主测试函数"""
    print("🚀 开始测试 aio-reward-server")
    print(f"目标服务器: {SERVER_URL}")
    print("-" * 50)
    
    # 检查服务器状态
    if not check_server_status():
        return
    
    # 运行测试
    test_server_basic()
    test_server_empty_request()
    test_server_invalid_data()
    
    print("\n" + "=" * 50)
    print("🎉 测试完成!")

if __name__ == "__main__":
    main()