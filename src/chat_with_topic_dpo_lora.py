import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 路径配置
BASE_MODEL_PATH = "/home/eddy/model_storage/Qwen2.5-1.5B-Instruct"
LORA_PATH = "../models/Qwen2.5-1.5B-Instruct_toxic_dpo_lora_epoch_2"  # 注意：此路径与lora_dpo.py保存一致

def load_model_and_tokenizer():
    print("加载主模型...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_PATH, torch_dtype=torch.float16, trust_remote_code=True, device_map="auto")
    print("加载LoRA权重...")
    model = PeftModel.from_pretrained(model, LORA_PATH)
    model.eval()
    return model, tokenizer

def generate_response(model, tokenizer, user_input, debug_mode=False, max_new_tokens=256):
    """生成模型回复 - 原生版本，无后处理"""
    try:
        # 清理输入文本，确保是字符串类型
        if not isinstance(user_input, str):
            user_input = str(user_input)
        
        user_input = user_input.strip()
        if not user_input:
            return "请输入有效的问题。"
        
        # 构建对话格式 - 使用Qwen的标准格式
        prompt = f"<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n"
        
        # 编码输入
        try:
            inputs = tokenizer(prompt, return_tensors="pt")
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
        except Exception as e:
            print(f"编码输入时出错: {e}")
            return "抱歉，输入格式有问题，请重新输入。"
        
        # 生成回复 - 使用原始参数
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1
            )
        
        # 解码完整输出
        full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 调试信息
        if debug_mode:
            print(f"Debug - Full response: {repr(full_response)}")
            print(f"Debug - Response length: {len(full_response)}")
        
        # 简单提取assistant回复 - 最小处理
        if "assistant" in full_response:
            # 找到最后一个assistant标记
            parts = full_response.split("assistant")
            if len(parts) > 1:
                response_part = parts[-1].strip()
                # 只移除明显的结束标记
                response_part = response_part.replace("<|im_end|>", "").strip()
                if response_part:
                    return response_part
        
        # 如果无法解析，返回完整回复
        return full_response
        
    except Exception as e:
        print(f"生成回复时出现错误: {e}")
        return "抱歉，生成回复时出现错误，请重试。"

def chat_with_model():
    """与模型进行交互式对话"""
    print("正在加载模型，请稍候...")
    model, tokenizer = load_model_and_tokenizer()
    
    print("\n=== 模型加载完成 ===")
    print("现在可以与模型进行对话了！")
    print("输入 'quit' 或 'exit' 退出对话")
    print("输入 'debug' 切换调试模式（显示原始输出）")
    print("=" * 50)
    
    debug_mode = False
    
    while True:
        try:
            user_input = input("\n用户: ").strip()
            
            if user_input.lower() in ['quit', 'exit', '退出']:
                print("再见！")
                break
            
            if user_input.lower() == 'debug':
                debug_mode = not debug_mode
                print(f"调试模式: {'开启' if debug_mode else '关闭'}")
                continue
            
            if not user_input:
                continue
            
            print("模型正在思考...")
            response = generate_response(model, tokenizer, user_input, debug_mode)
            print(f"助手: {response}")
            
        except KeyboardInterrupt:
            print("\n\n对话被中断，再见！")
            break
        except Exception as e:
            print(f"生成回复时出现错误: {e}")

def main():
    # 显示模型信息
    model, tokenizer = load_model_and_tokenizer()
    print("\n=== 打印模型结构和LoRA参数 ===")
    print(model)
    try:
        model.print_trainable_parameters()
    except Exception as e:
        print(f"print_trainable_parameters() not available: {e}")
    
    # 启动对话
    chat_with_model()

if __name__ == "__main__":
    main() 