# app.py
import os
import re
import time
import torch
import requests
from flask import Flask, request, jsonify, render_template, redirect, url_for, session
from diffusers import StableDiffusionPipeline,ControlNetModel, UniPCMultistepScheduler,StableDiffusionControlNetPipeline
import base64
from io import BytesIO
from PIL import Image

#----新增---
from werkzeug.utils import secure_filename
#更新generate():
app = Flask(__name__)
app.secret_key = "SOME_RANDOM_SECRET_KEY"


VALID_USERS = {
    "admin": {
        "password": "admin123",  # admin 密码
        "role": "admin"
    },
    "employee1": {
        "password": "111111",
        "role": "employee"
    },
    "employee2": {
        "password": "222222",
        "role": "employee"
    },
    "employee3": {
        "password": "333333",
        "role": "employee"
    }
}

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        # 2) 检查用户名、密码
        user_data = VALID_USERS.get(username)
        if user_data and user_data["password"] == password:
            # 登录成功
            session["username"] = username  # 标记已登录用户
            return redirect(url_for("index"))
        else:
            return "用户名或密码错误，请重试。"
    # 如果是 GET 请求, 返回登录页面
    return render_template("login.html")

@app.route("/index")
@app.route("/")
def index():
    # 3) 检查是否已登录
    if "username" not in session:
        return redirect(url_for("login"))

    # 若已登录, 获取角色
    username = session["username"]
    role = VALID_USERS[username]["role"]
    return render_template("index.html", username=username, role=role)

@app.route("/logout")
def logout():
    session.pop("username", None)
    return redirect(url_for("login"))

def generate_design_prompt_ollama(user_input: str, model_name="deepseek-r1:14b") -> str:
    """
    调用本地 ollama 服务，生成室内设计相关的 Prompt

"""
    system_prompt = (
        "System: 你是一位专业的室内设计师。请根据以下用户的室内需求，"
        "生成一段详细的英文或中英结合的文本Prompt，包含房间类型、风格、"
        "色调、材质、氛围、光照、装饰细节等，并在结尾附加一些常见的"
        "Stable Diffusion 风格关键词（如 8K, ultra-detailed, photorealistic 等）。"
        "请直接输出最终的 Prompt 文本即可。"
    )


    prompt_text = f"{system_prompt}\n\nUser: {user_input}\nAssistant:"
    payload = {
        "model": model_name,
        "prompt": prompt_text,
        "stream": False
    }
    url = "http://localhost:12345/api/generate"  # 记得修改为你的ollama实际端口或路径
    try:
        resp = requests.post(url, json=payload)
        print("Ollama status code:", resp.status_code)
        print("Ollama response text:", resp.text)
        resp_data = resp.json()
        return resp_data.get("response", "（提示：没有得到有效的回复）")
    except requests.exceptions.RequestException as e:
        return f"请求失败: {e}"

def clean_response(response: str) -> str:
    """
    去掉 <think>...</think> 这部分内容，只保留设计描述
    """
    return re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()

###############################################################################
# 2) 这里放 Stable Diffusion 的加载与生成逻辑
###############################################################################

print("正在加载 Stable Diffusion 模型...")

# 可以改成本地路径
model_id = "runwayml/stable-diffusion-v1-5"
pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16
)
# Mac M1/M2，用 mps；NVIDIA 用 cuda；否则可用 cpu
pipe.to("mps")

print("Stable Diffusion 加载完成.")

def generate_interior_image(prompt: str) -> str:
    """
    用Stable Diffusion 生成单张图, 返回保存的文件路径
    """
    with torch.autocast("mps"):
        image = pipe(prompt, guidance_scale=7.5, num_inference_steps=30).images[0]
    filename = f"static/interior_{int(time.time())}.png"
    image.save(filename)
    return filename


###############################################################################
# 3) Flask 路由: 前端发送描述 -> ollama -> clean -> SD -> 返回图片
###############################################################################


@app.route("/generate", methods=["POST"])
def generate():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No data"}), 400

    user_input = data.get("user_input", "").strip()
    if not user_input:
        return jsonify({"error": "User input is empty"}), 400

    # 新增：获取 'quantity'，若未提供则默认生成1张
    quantity = int(data.get("quantity", 1))

    # 1. 调用ollama生成prompt
    raw_prompt = generate_design_prompt_ollama(user_input)
    # ------ LoRA权重加载 ------
    lora_path = "/mnt/nas/lora-output/minimalist_lora/minimalist_lora.safetensors"
    pipe.load_lora_weights(lora_path)
    # 2. clean一下，并注入LoRA激活
    final_prompt = f"<lora:minimalist_lora:1.0> {clean_response(raw_prompt)}"

    # 3. 调用Stable Diffusion生成多张图
    image_paths = []
    for i in range(quantity):
        with torch.autocast("mps"):
            image = pipe(final_prompt, guidance_scale=7.5, num_inference_steps=30).images[0]
        filename = f"static/interior_{int(time.time())}_{i}.png"
        image.save(filename)
        image_paths.append(filename)

    # 4. 返回：多个文件路径 + prompt
    return jsonify({
        "prompt": final_prompt,
        "image_paths": image_paths
    })
@app.route("/img2img_page", methods=["GET"])
def show_img2img_form():
    return render_template("img2img.html")  # 确保这个文件在 templates/ 目录下

###############################################################################
# 4) 路由2: img2img 多次迭代 + Ollama 优化 Prompt
###############################################################################
@app.route("/img2img", methods=["POST"])
def img2img():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No data"}), 400

    # 前端传来的初始图片(Base64) + 用户输入描述
    init_image_b64 = data.get("init_image")
    user_prompt = data.get("prompt", "").strip()
    strength = float(data.get("strength", 0.3))
    num_iterations = int(data.get("num_iterations", 1))

    if not init_image_b64 or not user_prompt:
        return jsonify({"error": "缺少 init_image 或 prompt"}), 400

    # (1) 用 Ollama 优化用户描述
    raw_prompt = generate_design_prompt_ollama(user_prompt)
    final_prompt = clean_response(raw_prompt)

    print("=== 最终 Prompt ===")
    print(final_prompt)

    # (2) 解码初始图片
    header, encoded = init_image_b64.split(",", 1)
    init_image_data = base64.b64decode(encoded)
    init_image = Image.open(BytesIO(init_image_data)).convert("RGB")

    # (3) 多次迭代
    current_image = init_image
    result_images_b64 = []

    for i in range(num_iterations):
        out = pipe(
            prompt=final_prompt,
            image=current_image,
            strength=strength,
            guidance_scale=7.5
        )
        new_image = out.images[0]

        # a) 在后端保存到文件夹 (如 static/ )
        filename = f"static/img2img_{int(time.time())}_{i}.png"
        new_image.save(filename)
        print(f"已保存: {filename}")

        # b) 转为 Base64 返回前端
        buf = BytesIO()
        new_image.save(buf, format="PNG")
        b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
        data_url = f"data:image/png;base64,{b64_str}"

        result_images_b64.append(data_url)
        current_image = new_image  # 下一轮迭代的输入

    return jsonify({"images": result_images_b64})


def call_deepseek(user_message: str) -> str:
    """
    调用 Ollama 上的 deepseek 模型，返回生成的文本回复。
    你需要根据实际的 model 名称来填写 payload["model"]。
    """
    # Ollama 的 completions API 默认监听 http://localhost:11434/completions
    url = "http://localhost:12345/api/generate"

    # 假设你的 deepseek 模型名称是 "deepseek-r1:14b"，
    # 也可能是你在 serve 时指定的别的名字
    payload = {
        "model": "deepseek-r1:14b",  # 替换为你实际的 deepseek 模型名称
        "prompt": user_message,
        "stream": False
    }
    try:
        # 设置10秒超时，避免无响应时卡住
        resp = requests.post(url, json=payload, timeout=10)
        resp.raise_for_status()  # 如果返回非2xx，会抛异常
        data = resp.json()
        # ollama completions 返回的结构中一般有 "response"
        # 例如: { "response": "模型生成的文本..." }
        return data.get("response", "（deepseek无回复）")
    except requests.exceptions.RequestException as e:
        # 网络/请求错误
        raise RuntimeError(f"deepseek 调用失败: {str(e)}")

@app.route("/deepseek_chat", methods=["GET"])
def deepseek_chat():
    return render_template("deepseek_chat.html")

def build_prompt(history):
    # 你可以自定义格式，这里示例类似ChatGPT风格
    lines = [""]
    for role, content in history:
        if role == "user":
            lines.append(f"User: {content}")
        else:
            lines.append(f"Assistant: {content}")
    # 最后留个 Assistant: 让模型接着回答
    lines.append("Assistant:")
    return "\n".join(lines)

@app.route("/deepseek_chat_api", methods=["POST"])
def deepseek_chat_api():
    data = request.get_json()
    user_message = data.get("message", "")
    if not user_message:
        return jsonify({"error": "No message provided"}), 400

    # 从session里取出对话历史, 如果没有则初始化空列表
    if "conversation_history" not in session:
        session["conversation_history"] = []
    conversation_history = session["conversation_history"]

    # 1) 把用户本轮消息加到对话历史
    conversation_history.append(("user", user_message))

    # 2) 用对话历史构建 Prompt
    prompt_text = build_prompt(conversation_history)

    # 3) 准备请求 deepseek (Ollama) 的 payload
    payload = {
        "model": "deepseek-r1:14b",  # 根据你实际的deepseek模型名称修改
        "prompt": prompt_text,
        "stream": False
    }

    # 4) 调用 Ollama completions 接口
    #    (注意端口, 默认可能是11434, 也可能是别的)
    resp = requests.post("http://localhost:12345/api/generate", json=payload)
    resp.raise_for_status()
    # 解析 deepseek 返回
    answer = resp.json().get("response", "")

    # 5) 把 deepseek 的回答也加到对话历史
    conversation_history.append(("assistant", answer))

    # 6) 保存更新后的对话历史到 session
    session["conversation_history"] = conversation_history

    # 7) 返回给前端
    return jsonify({"reply": answer})
#---------------------未测试---------------------

# 全局加载一次


@app.route("/controlnet_page", methods=["GET"])
def show_controlnet_page():
    return render_template("controlnet_generate.html")

@app.route("/api/controleNet", methods=["POST"])
def generate_controlled_room_image(
    control_image_path: str,
    prompt: str,
    output_path="controlnet_result.png",
    num_inference_steps=30,
    guidance_scale=7.5
):
    controlnet_name = "lllyasviel/sd-controlnet-mlsd"
    sd_model_name = "runwayml/stable-diffusion-v1-5"

    controlnet = ControlNetModel.from_pretrained(controlnet_name, torch_dtype=torch.float16)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        sd_model_name,
        controlnet=controlnet,
        torch_dtype=torch.float16
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    # *************************cuda==> for windos**************
    pipe.to("mps")
    prompt = clean_response(generate_design_prompt_ollama(prompt))

    control_image = Image.open(control_image_path).convert("RGB")
    result = pipe(
        prompt=prompt,
        control_image=control_image,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale
    ).images[0]
    result.save(output_path)
    return result

#---------------------未测试---------------------




#--------------------模型训练部分---------------------

#图像上传接口（用于构建训练数据集）
@app.route("/upload_dataset", methods=["POST"])
def upload_dataset():
    # 参数 folder 代表风格子目录名（如 "minimalist"）
    folder = request.form.get("folder", "default")
    upload_dir = os.path.join("/mnt/nas/interior-lora", folder)  # 可改为本地路径
    os.makedirs(upload_dir, exist_ok=True)

    files = request.files.getlist("file")
    if not files:
        return jsonify({"error": "No files uploaded"}), 400

    saved = []
    for file in files:
        if file and file.filename.lower().endswith((".png", ".jpg", ".jpeg")):
            filename = secure_filename(file.filename)
            filepath = os.path.join(upload_dir, filename)
            file.save(filepath)
            saved.append(filename)

    return jsonify({
        "message": f"Saved {len(saved)} files",
        "saved_files": saved,
        "path": upload_dir
    })
#训练任务触发接口（调用 LoRA 训练脚本）
@app.route("/train_lora", methods=["POST"])
def train_lora():
    data = request.get_json()
    folder = data.get("folder", "default")
    steps = int(data.get("steps", 1000))

    dataset_path = os.path.join("/mnt/nas/interior-lora", folder)
    output_path = os.path.join("/mnt/nas/lora-output", folder + "_lora")

    if not os.path.exists(dataset_path):
        return jsonify({"error": "Dataset path not found"}), 404

    import subprocess
    subprocess.Popen([
        "accelerate", "launch", "train_network.py",
        f"--pretrained_model_name_or_path=runwayml/stable-diffusion-v1-5",
        f"--train_data_dir={dataset_path}",
        f"--output_dir={output_path}",
        "--resolution=512",
        "--train_batch_size=1",
        "--learning_rate=1e-4",
        f"--max_train_steps={steps}",
        "--network_alpha=128",
        "--network_module=networks.lora",
        "--save_model_as=safetensors"
    ])

    return jsonify({
        "message": f"Training started for {folder}",
        "dataset": dataset_path,
        "output": output_path
    })

@app.route("/upload_dataset_page", methods=["GET"])
def upload_dataset_page():
    return render_template("upload_dataset.html")


if __name__ == "__main__":
    app.run(debug=True, port=5000)