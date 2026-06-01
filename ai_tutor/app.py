import gradio as gr

from core.rag import RetrievalPipeline

pipeline = RetrievalPipeline()

def process_input(text_query, history):
    # Determine query from text input
    if text_query and text_query.strip():
        query = text_query.strip()
    else:
        # No valid query; return history unchanged
        return history

    # Append user query as a new chat entry with placeholder for response
    history.append((query, None))

    # Retrieve answer using the RAG pipeline
    response = pipeline.process_query(query)

    # Update the last entry with the model's response
    history[-1] = (query, response)
    return history

css = """
footer {display: none !important;}
body {background-color: #1e1e1e !important; color: #ffffff !important;}
.gradio-container {max-width: 850px !important; margin: 0 auto;}
"""

with gr.Blocks(title="AI & ML Tutor", css=css, theme=gr.themes.Base()) as demo:
    gr.Markdown("# 🤖 Multilingual AI/ML Tutor")
    gr.Markdown("Ask me anything about AI, Machine Learning, Deep Learning, Data Science, or Python. I can understand English, Hindi, and Hinglish, but I will reply exclusively in Hindi.")
    
    chatbot = gr.Chatbot(height=500, label="Chat")
    
    with gr.Row():
        with gr.Column(scale=8):
            text_input = gr.Textbox(placeholder="Type your question here...", show_label=False)

    with gr.Row():
        submit_btn = gr.Button("Ask", variant="primary")
        clear_btn = gr.Button("Clear")
        
    submit_btn.click(
        fn=process_input,
        inputs=[text_input, chatbot],
        outputs=[chatbot]
    )

    text_input.submit(
        fn=process_input,
        inputs=[text_input, chatbot],
        outputs=[chatbot]
    )
    
    clear_btn.click(lambda: [], None, chatbot)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7862, share=True)
