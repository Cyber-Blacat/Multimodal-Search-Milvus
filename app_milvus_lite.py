import streamlit as st
import os
from PIL import Image
import numpy as np
from transformers import AutoProcessor, AutoModel
import torch
from pymilvus import connections, Collection, utility

# 尝试导入Milvus Lite
try:
    from milvus import default_server
    MILVUS_LITE_AVAILABLE = True
except ImportError:
    MILVUS_LITE_AVAILABLE = False

st.set_page_config(layout="wide")

# --- 全局配置 ---
MODEL_PATH = "/hy-tmp/data/models/CLIP-ViT-bigG-14-laion2B-39B-b160k"
COLLECTION_NAME = "image_search_giant_10w"#enhance\giant
USE_MILVUS_LITE = True  # 设置为True使用Milvus Lite
MILVUS_PORT = 19530  # 固定Milvus端口，假设服务已在运行

# 数据目录配置
MILVUS_DATA_DIR = os.environ.get('MILVUS_DATA_DIR', '/hy-tmp/data/milvusdatabase/database')

@st.cache_resource
def load_model_and_connection(device="cpu"):
    """仅在应用启动时加载模型和建立连接，利用st.cache_resource实现单例模式"""
    print(f"Loading model from: {MODEL_PATH}")
    model = AutoModel.from_pretrained(MODEL_PATH).to(device)
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    print("Model and processor loaded.")
    
    # 直接连接到已运行的Milvus服务，不启动新实例
    print(f"Connecting to Milvus at localhost:{MILVUS_PORT}...")
    try:
        connections.connect("default", host="127.0.0.1", port=MILVUS_PORT)
        
        # 检查集合存在性（仅在启动时检查一次）
        if not utility.has_collection(COLLECTION_NAME):
            st.error(f"Milvus collection '{COLLECTION_NAME}' not found. Please run the indexing script first.")
            st.stop()
        
        # 加载集合到内存（仅在启动时加载一次）
        collection = Collection(COLLECTION_NAME)
        collection.load()
        print(f"Connected to Milvus collection: {COLLECTION_NAME}")
        print(f"Collection entities: {collection.num_entities}")

                # 检查集合中的数据
        if collection.num_entities == 0:
            st.error(f"Collection '{COLLECTION_NAME}' is empty. Please run the indexing script to insert data.")
            st.stop()
        
        # # 获取前 5 个实体以检查数据是否正确插入——以下部分可删除
        # try:
        #     results = collection.query(expr="id in [1,2,3,4,5]", output_fields=["id", "img_path"])
        #     print(f"Sample data: {results}")
        # except Exception as e:
        #     print(f"Failed to query sample data: {e}")
        # #以上部分至截断位置可删除

        return model, processor, collection
        
    except Exception as e:
        st.error(f"Failed to connect to Milvus: {str(e)}")
        st.stop()

def search_similar_images(collection, query_embedding, top_k=30):
    """优化后的搜索逻辑，直接使用已加载的集合"""
    search_params = {
        "metric_type": "COSINE",  # Inner Product-IP,L2,COSINE，其他文本类详见：https://milvus.io/docs/zh/metric.md
        "params": {"nprobe": 50}
    }
    
    # 直接执行搜索，无需重新加载集合
    results = collection.search(
        data=[query_embedding.tolist()],
        anns_field="embedding",
        param=search_params,
        limit=top_k,
        output_fields=["img_path"]
    )
    
    # 解析结果
    img_paths = []
    distances = []
    for hits in results:
        for hit in hits:
            img_paths.append(hit.entity.get("img_path"))
            distances.append(hit.score)
    return img_paths, distances

# --- 预计算与初始化 ---
device = "cuda" if torch.cuda.is_available() else "cpu"

# 利用缓存加载模型和连接（仅在启动时执行）
model, processor, collection = load_model_and_connection(device)

# --- UI布局 ---
st.title("🖼️ Milvus Lite Image Search with Transformers")

# Sidebar
st.sidebar.title("Search Options")
# options
search_mode = st.sidebar.selectbox('Search mode', ('Text', 'Upload Image', ))# 'Image From Database'))
num_search = st.sidebar.slider('Number of search results', 1, 80, 10)
images_per_row = st.sidebar.slider('Images per row', 1, 20, 5)

# # Milvus Status
# st.sidebar.subheader("Milvus Status")
# if USE_MILVUS_LITE and MILVUS_LITE_AVAILABLE:
#     st.sidebar.success("✅ Using Milvus Lite")
#     st.sidebar.info(f"🔗 Port: {MILVUS_PORT}")
#     st.sidebar.info(f"💾 Data: {os.path.basename(MILVUS_DATA_DIR)}")
# else:
#     st.sidebar.info("🔗 Using Milvus Server")

# try:
#     entity_count = collection.num_entities
#     st.sidebar.info(f"📊 Total images: {entity_count:,}")
# except:
#     st.sidebar.error("❌ Connection failed")


# --- 搜索逻辑（移除重复加载）---
query_features = None

if search_mode == 'Image From Database':
    st.sidebar.subheader("Select an image from the database")
    try:
        # 获取集合中的实体总数
        total_entities = collection.num_entities
        if total_entities == 0:
            st.error("Database is empty. Please build the index first.")
            st.stop()
            
        # 初始化会话状态
        if "img_index" not in st.session_state:
            st.session_state.img_index = 0
        
        # 定义回调函数同步滑块和数字输入
        def sync_slider():
            st.session_state.img_index = min(st.session_state.img_number, total_entities - 1)
        
        def sync_number():
            st.session_state.img_index = min(st.session_state.img_slider, total_entities - 1)
        
        # 创建交互组件
        col1, col2 = st.sidebar.columns([2, 1])
        with col1:
            img_idx = st.slider(
                'Image index', 
                0, 
                total_entities - 1, 
                value=st.session_state.img_index,
                key="img_slider",
                on_change=sync_number
            )
        with col2:
            img_idx = st.number_input(
                'Index', 
                min_value=0, 
                max_value=total_entities - 1, 
                value=st.session_state.img_index,
                key="img_number",
                on_change=sync_slider
            )
        
        # 转换为Milvus ID (从1开始)
        milvus_id = img_idx
        
        # 执行查询
        query_result = collection.query(
            expr=f"id == {milvus_id}", 
            output_fields=["img_path"]
        )
        
        if query_result:
            img_path = query_result[0]["img_path"]
            st.subheader("Query Image")
            
            # 处理图像显示
            try:
                img = Image.open(img_path).convert('RGB')
                max_size = 1024
                img_width, img_height = img.size
                
                # 调整图像尺寸
                if img_width > max_size or img_height > max_size:
                    if img_width > img_height:
                        new_size = (max_size, int(max_size * img_height / img_width))
                    else:
                        new_size = (int(max_size * img_width / img_height), max_size)
                    display_img = img.resize(new_size, Image.Resampling.LANCZOS)
                else:
                    display_img = img
                
                # 显示图像
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    st.image(
                        display_img, 
                        caption=f'Query Image: {os.path.basename(img_path)}', 
                        use_column_width=True
                    )
                
                # 生成图像特征
                with torch.no_grad():
                    inputs = processor(images=img, return_tensors="pt").to(device)
                    query_features = model.get_image_features(pixel_values=inputs.pixel_values)
                    
            except Exception as img_err:
                st.error(f"Error loading image: {str(img_err)}")
                st.stop()
                
        else:
            st.error(f"Image with ID {milvus_id} not found in the database")
            st.stop()
            
    except Exception as e:
        st.error(f"Database operation failed: {str(e)}")
        st.stop()


elif search_mode == 'Upload Image':
    st.sidebar.subheader("Upload your own image")
    uploaded_file = st.sidebar.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png', 'webp'])
    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert('RGB')
        st.subheader("Query Image")
        # 图像尺寸处理
        max_size = 1024
        img_width, img_height = img.size
        if img_width > max_size or img_height > max_size:
            new_size = (max_size, int(max_size * img_height / img_width)) if img_width > img_height else (int(max_size * img_width / img_height), max_size)
            display_img = img.resize(new_size, Image.Resampling.LANCZOS)
        else:
            display_img = img
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.image(display_img, use_column_width=True)
            
        with torch.no_grad():
            inputs = processor(images=img, return_tensors="pt").to(device)
            query_features = model.get_image_features(pixel_values=inputs.pixel_values)
    else:
        st.info("Please upload an image")
        st.stop()

else:  # Text search
    query_text = st.text_input('Enter a search term:')
    if query_text:
        with torch.no_grad():
            inputs = processor(text=query_text, return_tensors="pt", padding=True).to(device)
            query_features = model.get_text_features(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask)
    else:
        st.info("Please enter a search term")
        st.stop()

# --- 搜索与展示（使用缓存的集合）---
if query_features is not None:
    # 归一化特征（仅计算一次）
    query_features /= query_features.norm(dim=-1, keepdim=True)
    query_embedding = query_features.detach().cpu().numpy().astype(np.float32)[0]
    
    try:
        match_path_list, distances = search_similar_images(collection, query_embedding, num_search)
        
        st.header("Search Results")
        if USE_MILVUS_LITE:
            st.caption(f"Found {len(match_path_list)} similar images using Milvus Lite")
        else:
            st.caption(f"Found {len(match_path_list)} similar images using Milvus")
            
        # 网格展示结果
        num_rows = (num_search + images_per_row - 1) // images_per_row
        for i in range(num_rows):
            cols = st.columns(images_per_row)
            for j in range(images_per_row):
                idx = i * images_per_row + j
                if idx < len(match_path_list):
                    path = match_path_list[idx]
                    score = distances[idx]
                    try:
                        img = Image.open(path).convert('RGB')
                        cols[j].image(img, caption=f'Score: {score:.3f} | {os.path.basename(path)}', use_column_width=True)
                    except FileNotFoundError:
                        cols[j].warning(f"Image not found at {path}")
                        
    except Exception as e:
        st.error(f"Search failed: {str(e)}")
