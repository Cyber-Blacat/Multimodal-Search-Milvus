#!/usr/bin/env python3
"""
使用Milvus Lite直接在Python中启动Milvus服务
适合开发和测试环境
"""

import os
import time
import subprocess
import sys
from milvus import default_server
from pymilvus import connections, utility

def install_milvus_lite():
    """安装Milvus Lite"""
    print("📦 Installing Milvus Lite...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "milvus"])
        print("✅ Milvus Lite installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install Milvus Lite: {e}")
        return False
    return True

def start_milvus_lite(data_dir="/hy-tmp/data/milvusdatabase/database"):
    """启动Milvus Lite服务"""
    print(f"🚀 Starting Milvus Lite with data directory: {data_dir}")
    
    # 确保数据目录存在
    os.makedirs(data_dir, exist_ok=True)
    
    # 获取绝对路径
    abs_data_dir = os.path.abspath(data_dir)
    print(f"📁 Data will be stored in: {abs_data_dir}")
    
    try:
        # 设置数据目录环境变量
        os.environ['MILVUS_DATA_PATH'] = abs_data_dir
        
        # 启动Milvus Lite服务器
        default_server.set_base_dir(abs_data_dir)  # 设置数据目录
        default_server.start()
        print("✅ Milvus Lite started successfully!")
        
        # 等待服务启动
        time.sleep(2)
        
        # 测试连接
        connections.connect(
            alias="default",
            host='127.0.0.1',
            port=default_server.listen_port
        )
        
        print(f"🔗 Connected to Milvus Lite on port {default_server.listen_port}")
        print(f"💾 Data directory: {abs_data_dir}")
        return True
        
    except Exception as e:
        print(f"❌ Failed to start Milvus Lite: {e}")
        return False

def stop_milvus_lite():
    """停止Milvus Lite服务"""
    print("🛑 Stopping Milvus Lite...")
    try:
        default_server.stop()
        print("✅ Milvus Lite stopped successfully!")
    except Exception as e:
        print(f"❌ Failed to stop Milvus Lite: {e}")

def check_milvus_status():
    """检查Milvus服务状态"""
    try:
        connections.connect("default", host="127.0.0.1", port=default_server.listen_port)
        collections = utility.list_collections()
        print(f"📊 Milvus is running. Collections: {collections}")
        print(f"🔗 Port: {default_server.listen_port}")
        print(f"💾 Data directory: {os.environ.get('MILVUS_DATA_PATH', 'default')}")
        return True
    except Exception as e:
        print(f"❌ Milvus is not running: {e}")
        return False

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Milvus Lite管理工具")
    parser.add_argument("action", choices=["start", "stop", "status", "install"], 
                       help="要执行的操作")
    parser.add_argument("--data-dir", default="/hy-tmp/data/milvusdatabase/database", 
                       help="数据存储目录 (默认: /hy-tmp/data/milvusdatabase/database)")
    
    args = parser.parse_args()
    
    if args.action == "install":
        install_milvus_lite()
    elif args.action == "start":
        if start_milvus_lite(args.data_dir):
            print("🎉 Milvus Lite is ready to use!")
            print(f"💡 Data is stored in: {os.path.abspath(args.data_dir)}")
            print("💡 Use 'python start_milvus_lite.py stop' to stop the service")
            
            # 保持服务运行
            try:
                print("⏳ Press Ctrl+C to stop the service...")
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                stop_milvus_lite()
    elif args.action == "stop":
        stop_milvus_lite()
    elif args.action == "status":
        check_milvus_status() 