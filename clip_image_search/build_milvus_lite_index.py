import pickle
import numpy as np
import click
import time
import os
from milvus import default_server
from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility

@click.command()
@click.option('--embeddings_path', default='database-milvus/embeddings-milvus-lite.pkl', help='Path to the embeddings pickle file.')
@click.option('--collection_name', default='image_search_giant_10w', help='Name of the Milvus collection.')
@click.option('--dimension', default=768, help='Dimension of the embeddings.')
@click.option('--data_dir', default='/hy-tmp/data/milvusdatabase/database', help='Directory to store Milvus data.')
def create_milvus_lite_collection(embeddings_path, collection_name, dimension, data_dir):
    """
    使用Milvus Lite创建集合并插入嵌入向量
    """
    print(f"Loading embeddings from {embeddings_path}...")
    with open(embeddings_path, 'rb') as f:
        results = pickle.load(f)

    embeddings = np.array(results['embedding'], dtype=np.float32)
    img_paths = results['img_path']
    
    print(f"Loaded {len(embeddings)} embeddings with dimension {embeddings.shape[1]}")
    
    # 确保数据目录存在
    os.makedirs(data_dir, exist_ok=True)
    abs_data_dir = os.path.abspath(data_dir)
    print(f"📁 Data will be stored in: {abs_data_dir}")
    
    # 启动Milvus Lite
    print("🚀 Starting Milvus Lite...")
    try:
        # 设置数据目录
        os.environ['MILVUS_DATA_PATH'] = abs_data_dir
        default_server.set_base_dir(abs_data_dir)
        
        default_server.start()
        time.sleep(2)  # 等待服务启动
        print(f"✅ Milvus Lite started on port {default_server.listen_port}")
    except Exception as e:
        print(f"❌ Failed to start Milvus Lite: {e}")
        return
    
    # 连接到Milvus Lite
    print("🔗 Connecting to Milvus Lite...")
    try:
        connections.connect("default", host="127.0.0.1", port=default_server.listen_port)
        print("✅ Connected to Milvus Lite")
    except Exception as e:
        print(f"❌ Failed to connect to Milvus Lite: {e}")
        default_server.stop()
        return
    
    # 删除已存在的集合（如果存在）
    if utility.has_collection(collection_name):
        print(f"🗑️ Dropping existing collection: {collection_name}")
        utility.drop_collection(collection_name)
    
    # 定义集合schema
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="img_path", dtype=DataType.VARCHAR, max_length=500),#路径长度
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=embeddings.shape[1])
    ]
    
    schema = CollectionSchema(fields, f"Image search collection with {embeddings.shape[1]}D embeddings")
    
    # 创建集合
    print(f"📦 Creating collection: {collection_name}")
    collection = Collection(collection_name, schema)
    
    # 准备数据
    data = [
        img_paths,  # img_path字段
        embeddings.tolist()  # embedding字段
    ]
    
    # 分批插入数据，避免gRPC单条消息过大
    print("📥 Inserting data into collection...")
    batch_size = 2000  # 可根据实际情况调整
    total = len(img_paths)
    for i in range(0, total, batch_size):
        batch_img_paths = img_paths[i:i+batch_size]
        batch_embeddings = embeddings[i:i+batch_size].tolist()
        batch_data = [
            batch_img_paths,
            batch_embeddings
        ]
        insert_result = collection.insert(batch_data)
        print(f"✅ Inserted batch {i//batch_size + 1}, count: {len(batch_img_paths)}")

    # 调用 flush() 方法确保数据被写入磁盘
    collection.flush()
    print(f"📝 Flushed data. Collection entities: {collection.num_entities}")
    
    # 创建索引
    print("🔍 Creating index...")
    index_params = {
        "metric_type": "COSINE",  # Inner Product (适合归一化向量)IP,L2,COSINE见https://milvus.io/docs/zh/metric.md
        "index_type": "IVF_FLAT",#FLAT,IVF_FLAT,IVF,SCANN,HNSW
        "params": {"nlist": min(64, len(embeddings) // 4)}  # 根据数据量调整
    }
    
    collection.create_index("embedding", index_params)
    print("✅ Index created successfully")
    
    # 加载集合到内存
    print("💾 Loading collection...")
    collection.load()
    print("✅ Collection loaded successfully")
    
    # 验证集合
    print(f"📊 Collection entities count: {collection.num_entities}")
    
    print(f"🎉 Milvus Lite collection '{collection_name}' created successfully!")
    print(f"🔗 Milvus Lite is running on port {default_server.listen_port}")
    print(f"💾 Data stored in: {abs_data_dir}")
    print("💡 You can now run the search application!")
    
    # 保持服务运行
    try:
        print("⏳ Press Ctrl+C to stop Milvus Lite...")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n🛑 Stopping Milvus Lite...")
        default_server.stop()
        print("✅ Milvus Lite stopped")

if __name__ == "__main__":
    create_milvus_lite_collection() 