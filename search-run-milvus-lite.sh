#!/bin/bash

# 配置参数
EMBEDDING_FILE="database-milvus/embeddings-10w.pkl"
MILVUS_DATA_DIR="/hy-tmp/data/milvusdatabase/database"
STREAMLIT_PORT=8080
STREAMLIT_ADDRESS="0.0.0.0"
MILVUS_COLLECTION="image_search_giant_10w" #enhance\giant这里没法给到APP，需要在其中单独硬编码,
MILVUS_PORT=19530  # 假设Milvus服务已在运行并监听此端口

# 启动基于Milvus Lite的图像搜索应用
echo "🚀 Starting Milvus Lite Image Search Application..."

# 检查必要文件是否存在
if [ ! -f "$EMBEDDING_FILE" ]; then
    echo "❌ Error: $EMBEDDING_FILE not found. Please run 1_generate_embeddings.sh first."
    exit 1
fi

# 安装Milvus Lite（如果需要）
echo "📦 Checking Milvus Lite installation..."
python -c "
try:
    from milvus import default_server
    print('✅ Milvus Lite is available')
except ImportError:
    print('📦 Installing Milvus Lite...')
    import subprocess
    import sys
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'milvus'])
        print('✅ Milvus Lite installed successfully')
    except subprocess.CalledProcessError as e:
        print(f'❌ Error installing Milvus Lite: {e}')
        import sys
        sys.exit(1)
"

if [ $? -ne 0 ]; then
    echo "Milvus Lite installation check failed. Exiting..."
    exit 1
fi

# 检查集合是否存在（不启动/停止Milvus服务）
echo "🔍 Checking Milvus collection..."
python -c "
from pymilvus import connections, utility
import sys

try:
    # 连接到已运行的Milvus服务
    connections.connect('default', host='127.0.0.1', port=$MILVUS_PORT)
    
    if utility.has_collection('$MILVUS_COLLECTION'):
        print('✅ Milvus collection found')
    else:
        print('❌ Milvus collection not found. Please run 2_build_milvus_lite_index.sh first.')
        exit(1)
        
except Exception as e:
    print(f'❌ Connection failed: {e}')
    print('❌ Make sure Milvus is running on port $MILVUS_PORT')
    exit(1)
"

if [ $? -ne 0 ]; then
    echo "Milvus Lite check failed. Exiting..."
    exit 1
fi

echo "✅ All requirements satisfied."
echo "🔄 Starting Streamlit app with Milvus Lite..."

# 启动应用
streamlit run app_milvus_lite.py --server.port $STREAMLIT_PORT --server.address $STREAMLIT_ADDRESS

echo "🎉 Milvus Lite Image Search is now running!"
echo "📱 Access the app at: http://localhost:$STREAMLIT_PORT"
