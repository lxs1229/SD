# Web Stable Diffusion

基于 **Flask + Stable Diffusion + ControlNet + Ollama (DeepSeek)** 的 Web 应用，用于 **室内设计生成、图像编辑 (img2img)、ControlNet 辅助生成** 以及 **LoRA 微调训练**。  

---

## ✨ 功能特性

- **用户登录系统**  
  - 支持多用户（管理员 / 员工），通过 session 管理登录状态。  

- **文本生成图像 (Text2Img)**  
  - 输入房间需求 → 调用 **Ollama (DeepSeek)** 生成设计 Prompt → 使用 **Stable Diffusion** 渲染。  
  - 支持多张图片生成。  

- **图生图 (Img2Img)**  
  - 上传初始图像 + 用户描述 → 多次迭代优化生成。  

- **ControlNet 支持**  
  - 使用 **MLSD ControlNet** 控制结构化生成。  

- **LoRA 训练模块**  
  - 上传数据集 (图片)，自动保存到 NAS / 本地目录。  
  - 一键触发 **LoRA 训练**，生成风格化模型权重。  

---

## 📦 安装步骤

1. **克隆仓库**
   ```bash
   git clone https://github.com/你的用户名/Web_stable_diffusion.git
   cd Web_stable_diffusion
2. **创建虚拟环境 & 安装依赖**

   ```bash
   conda create -n websd python=3.10
   conda activate websd
   pip install -r requirements.txt
3. **准备模型**
   
   - 默认加载 `runwayml/stable-diffusion-v1-5`
   - 可自定义 LoRA 路径（默认 `/mnt/nas/lora-output/`）  

4. **启动服务**
   
   ```bash
   python app.py
   默认运行在 http://127.0.0.1:5000
## 🚀 使用方法

1. **登录**
   
   - 打开 `http://127.0.0.1:5000/login`  
   - 使用预设账号登录（见 `app.py` 中 `VALID_USERS`）

2. **生成图像**
   
   - 文本生成：访问 `/generate` 接口，POST 输入：
     ```json
     {
       "user_input": "modern minimalist living room",
       "quantity": 2
     }
     ```
   - 图生图：访问 `/img2img` 接口，POST 输入初始图像 + prompt。
  
