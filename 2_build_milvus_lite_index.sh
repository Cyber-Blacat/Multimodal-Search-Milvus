#!/bin/bash
# This script builds the Milvus Lite collection from the generated embeddings.

# --- Configuration ---
DATABASE_DIR="/hy-tmp/workspace/milvus-image-search/database-milvus"
EMBEDDINGS_PATH="$DATABASE_DIR/embeddings-10w.pkl"
COLLECTION_NAME="image_search_giant_10w" #注意开头必须是英文字母

# 数据目录配置 - 可以通过环境变量或参数指定
MILVUS_DATA_DIR="${MILVUS_DATA_DIR}"  # 默认环境配置: /hy-tmp/data/milvusdatabase/database

# 检查命令行参数
if [ "$1" != "" ]; then
    MILVUS_DATA_DIR="$1"
fi

# --- Script ---
echo ">>>Building Milvus Lite collection..."
echo "📁Data directory: $MILVUS_DATA_DIR"

# Change to the script's directory to ensure correct relative paths
cd "$(dirname "$0")"

if [ ! -f "$EMBEDDINGS_PATH" ]; then
    echo "Error: Embeddings file not found at $EMBEDDINGS_PATH"
    echo "Please run '1_generate_embeddings.sh' first."
    exit 1
fi

# Install Milvus Lite if needed
echo "📦 Checking Milvus Lite installation..."
python -c "
try:
    from milvus import default_server
    print('✅ Milvus Lite is available')
except ImportError:
    print('📦 Installing Milvus Lite...')
    import subprocess
    import sys
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'milvus'])
    print('✅ Milvus Lite installed successfully')
"
#开始创建milvus lite collection
python clip_image_search/build_milvus_lite_index.py \
    --embeddings_path "$EMBEDDINGS_PATH" \
    --collection_name "$COLLECTION_NAME" \
    --data_dir "$MILVUS_DATA_DIR"

echo ">>> Milvus Lite collection built successfully!"
echo ">>> Collection name: $COLLECTION_NAME"
echo ">>> Data directory: $MILVUS_DATA_DIR"
echo 