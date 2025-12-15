# 🚀 多模态检索项目 (基于Milvus Lite向量数据库) 

本项目是一个基于 Milvus Lite 的轻量级图像搜索系统。与需要 Docker 的标准 Milvus 不同，Milvus Lite 可以直接在 Python 环境中运行，极大地简化了部署和开发过程。

本文档将详细说明如何根据您的代码和数据，一步步地运行本项目。

## ⚙️ 代码执行流程

本项目的核心代码流程分为三个主要步骤，由三个独立的 Shell 脚本控制。请务必按照以下顺序执行：

1.  **生成嵌入向量 (`1_generate_embeddings.sh`)**:
    - **作用**: 读取原始图片文件，使用指定的 CLIP 模型提取特征，并将这些特征（嵌入向量）保存为一个 `.pkl` 文件。
    - **这是整个流程的第一步，是后续步骤的数据基础。**

2.  **构建 Milvus 索引 (`2_build_milvus_lite_index.sh`)**:
    - **作用**: 读取上一步生成的 `.pkl` 文件，在 Milvus Lite 中创建一个集合（Collection），并将所有向量数据导入其中，建成索引。
    - **这一步负责将数据加载到向量数据库中，为搜索做准备。**

3.  **启动搜索应用 (`search-run-milvus-lite.sh`)**:
    - **作用**: 启动一个 Streamlit Web 应用。该应用会连接到 Milvus Lite，提供一个用户界面，让您可以通过文本或图像进行实时搜索。
    - **这是项目的最终成果，提供交互式搜索功能。**

---

## 🛠️ 操作指南

### 第 1 步：准备环境和配置

1.  **安装依赖**:
    ```bash
    pip install -r requirements_milvus_lite.txt
    ```

2.  **配置 `1_generate_embeddings.sh`**:
    - 打开 `1_generate_embeddings.sh` 文件，**必须修改**以下变量：
      - `IMG_DIR`: 指向您存放图片数据集的目录。
      - `MODEL_PATH`: 指向您本地的 CLIP 模型目录。
      - `DATABASE_DIR`: 定义生成的特征向量文件 (`.pkl`) 的存放位置。

### 第 2 步：生成特征向量

完成配置后，运行第一个脚本：
```bash
./1_generate_embeddings.sh
```
- 脚本执行成功后，您应该会在 `DATABASE_DIR` 目录下看到一个 `.pkl` 文件。

### 第 3 步：构建向量索引

1.  **配置 `2_build_milvus_lite_index.sh` (可选)**:
    - 打开 `2_build_milvus_lite_index.sh` 文件。通常您**不需要**修改，但可以关注：
      - `EMBEDDINGS_PATH`: 脚本会自动使用上一步生成的 `.pkl` 文件路径。
      - `COLLECTION_NAME`: Milvus 集合的名称，可以自定义。
      - `MILVUS_DATA_DIR`: Milvus Lite 数据库文件的存储位置。默认为空，可以通过环境变量或脚本参数修改。

2.  **运行脚本**:
    ```bash
    ./2_build_milvus_lite_index.sh
    ```
- 此脚本会自动安装 Milvus Lite（如果尚未安装），并完成索引构建。

### 第 4 步：启动并使用搜索应用

1.  **配置 `search-run-milvus-lite.sh` (可选)**:
    - 打开 `search-run-milvus-lite.sh`。通常您**不需要**修改，但可以关注：
      - `STREAMLIT_PORT`: Web 应用的访问端口，默认为 `8080`。

2.  **运行一键启动脚本**:
    ```bash
    ./search-run-milvus-lite.sh
    ```
- 脚本会检查之前的步骤是否完成，然后启动应用。

3.  **访问应用**:
    - 打开浏览器，访问 `http://localhost:8080` (或您自定义的端口)，即可开始使用图像搜索功能。

## 📁 文件结构
```
.
├── app_milvus_lite.py             # Streamlit 应用主程序
├── clip_image_search/             # 核心搜索逻辑
│   ├── extract_embeddings.py      # 脚本1调用的Python文件：提取图像特征
│   └── build_milvus_lite_index.py # 脚本2调用的Python文件：构建Milvus索引
├── 1_generate_embeddings.sh       # 脚本1：生成嵌入
├── 2_build_milvus_lite_index.sh   # 脚本2：构建索引
├── search-run-milvus-lite.sh      # 脚本3：一键启动应用
├── start_milvus_lite.py           # Milvus Lite 服务管理工具 (高级)
├── requirements_milvus_lite.txt   # Python 依赖
└── README.md                      # 本文档
```

## 🌟 特点
- **零配置**: 无需 Docker 或复杂配置。
- **轻量级**: 资源占用少，启动快。
- **功能完整**: 支持向量搜索、索引和数据持久化。
- **开发友好**: 适合快速开发和测试。

## 🐛 常见问题

- **`Milvus Lite not available` 或 `No module named 'milvus'`**:
  请确保已安装所有依赖：`pip install -r requirements_milvus_lite.txt`
- **`Collection not found`**:
  集合（Collection）不存在。请先运行 `./2_build_milvus_lite_index.sh` 来构建索引。
- **端口被占用**:
  如果 `8669` 端口被占用，可以在启动时指定新端口：
  `streamlit run app_milvus_lite.py --server.port <new_port>`
- **图像文件找不到**:

  请检查 `1_generate_embeddings.sh` 中设置的图像路径是否正确。 
