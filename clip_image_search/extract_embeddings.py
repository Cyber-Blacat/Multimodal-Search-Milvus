import os
import pickle
import torch
import click
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import CLIPProcessor, CLIPModel 
from search_dataset import ClipSearchDataset 

@click.command()
@click.option('--img_dir', default='/hy-tmp/data/image-database/image10w', help='Directory of images.')
@click.option('--save_path', default='database-milvus/embeddings-10w.pkl', help='Path to save the embeddings.')
@click.option('--batch_size', default=256, help='Batch size for DataLoader.')
@click.option('--num_workers', default=40, help='Number of workers for DataLoader.')
# 可选模型路径示例：
# OpenAI: 'openai/clip-vit-base-patch32', 'openai/clip-vit-large-patch14', '/hy-tmp/data/models/clip-ViT-L-14-336'
# LAION: 'laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K', 'laion/CLIP-ViT-g-14-laion2B-s12B-b42K', 'laion/CLIP-ViT-H-14-laion400m_e32'
@click.option('--model_path', default='/hy-tmp/data/models/CLIP-ViT-bigG-14-laion2B-39B-b160k', help='Path to Hugging Face model directory.')
def compute_embeddings(img_dir, save_path, batch_size, num_workers, model_path):
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- 核心修改部分 ---
    # 1. 加载模型和处理器
    print(f"Loading model from: {model_path}")
    model = CLIPModel.from_pretrained(model_path).to(device)
    processor = CLIPProcessor.from_pretrained(model_path)

    # 使用自定义的预处理函数来处理单个图像
    def preprocess_single_image(image):
        # 对单个PIL图像进行处理，返回tensor
        inputs = processor(images=image, return_tensors="pt")
        return inputs['pixel_values'].squeeze(0)  # 移除batch维度
    
    dataset = ClipSearchDataset(img_dir=img_dir, preprocess=preprocess_single_image)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    img_path_list, embedding_list = [], []
    for img_tensors, img_path in tqdm(dataloader):
        with torch.no_grad():
            # img_tensors 现在是正确的批量tensor格式
            features = model.get_image_features(pixel_values=img_tensors.to(device))
            
            # 归一化 (这一步保持和检索时一致)
            features /= features.norm(dim=-1, keepdim=True)

            embedding_list.extend(features.detach().cpu().numpy())
            img_path_list.extend(img_path)

    result = {'img_path': img_path_list, 'embedding': embedding_list}
    with open(save_path, 'wb') as f:
        pickle.dump(result, f, protocol=4)

    print(f"Embeddings saved to {save_path}")

if __name__ == "__main__":
    compute_embeddings()