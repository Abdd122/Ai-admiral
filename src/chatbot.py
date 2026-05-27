
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import gradio as gr

# Set the device to a GPU if available, otherwise use a CPU
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load the tokenizer and model from Hugging Face
model_name = "Qwen/Qwen2-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)

# --- This function will handle the chat logic ---
def chat_with_bot(user_input, personality):
    # Define the system prompt based on the selected personality
    if personality == "General Assistant":
        system_prompt = "You are a helpful assistant. Please respond in a friendly manner."
    elif personality == "Cybersecurity Expert":
        system_prompt = "You are a cybersecurity expert. Discuss vulnerabilities, threats, and mitigation strategies."
    elif personality == "Programming Expert":
        system_prompt = "You are a programming expert. Provide code examples and explain programming concepts."
    else:
        system_prompt = "You are a helpful assistant."

    # Create the prompt for the model
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    generated_ids = model.generate(
        model_inputs.input_ids,
        max_new_tokens=512
    )
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    return response
# --- End of the chat logic function ---

# --- This is the Gradio interface ---
with gr.Blocks() as demo:
    gr.Markdown("## Arabic Chatbot with Multiple Personalities")
    
    with gr.Row():
        with gr.Column():
            user_input = gr.Textbox(label="You")
            personality = gr.Dropdown(
                ["General Assistant", "Cybersecurity Expert", "Programming Expert"],
                label="Choose a personality",
                value="General Assistant"
            )
            submit_button = gr.Button("Send")
        
        with gr.Column():
            chatbot_output = gr.Textbox(label="Bot")

    submit_button.click(
        chat_with_bot,
        inputs=[user_input, personality],
        outputs=chatbot_output
    )

# Launch the Gradio interface to be accessible within the server
demo.launch(server_name="0.0.0.0")
