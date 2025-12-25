import streamlit as st
from google import genai
import time
import pandas as pd
import plotly.express as px
from groq import Groq

#Initial setup
st.set_page_config(page_title="LLM Benchmarking", layout="wide")
st.title("LLM Benchmarking Dashboard")
st.subheader("Compare as many LLMs as you want! Side by side.")
st.divider()

#LLMs initialization
client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
groq_client = Groq(api_key=st.secrets["GROQ_API_KEY"]) 

#Method initialization
def call_gemini(prompt):
    #starting timer upon function call
    start = time.time()
    #request response from gemini
    response = client.models.generate_content(model = "gemini-2.5-flash", contents=prompt)
    #ending timer upon receiving response
    end = time.time()
    #calculate token usage
    if response.usage_metadata:
        token_count = response.usage_metadata.total_token_count
    else:
        #divide by 4 as an estimate of token usage
        token_count = len(response.text) //4
    #generate response time and return values
    return response.text, end - start, token_count

def call_llama(prompt):
    #starting timer upon function call
    start = time.time()
    response_groq = groq_client.chat.completions.create(model="llama-3.1-8b-instant", 
                                                        messages=[{"role": "user", "content": prompt}], temperature=0.5)
    #ending timer upon receiving response
    end = time.time()
    #response count
    content = response_groq.choices[0].message.content
    #token count
    token_count = response_groq.usage.total_tokens
    return content, end - start, token_count

#Design inteface
with st.sidebar:
    st.title("Choose models")
    use_gemini = st.checkbox("Gemini 2.5 Flash", value=True)
    use_groq = st.checkbox("Llamaa-3.1", value=True)

#chat interface
prompt = st.chat_input("Enter your prompt")

if prompt:
    comparisons = []
    if use_gemini:
        comparisons.append("Gemini 2.5 Flash")
    if use_groq:
        comparisons.append("Llama-3.1")
    #comparisons
    cols = st.columns(len(comparisons))
    results = []

    for i, comparison_name in enumerate(comparisons):
        with cols[i]:
            st.subheader(comparison_name)
            if comparison_name == "Gemini 2.5 Flash":
                content, latency, tokens = call_gemini(prompt)
            else:
                content, latency, tokens = call_llama(prompt)
        
        st.caption(f"Latency: {latency:.2f} seconds | Tokens: {tokens}")
        st.write (content)
        
        if latency > 0:
            results.append({
                "Model": comparison_name,
                "Latency (s)": latency,
                "Tokens": tokens,
                "Throughput (tokens/s)": tokens / latency
            })
    if results:
        df = pd.DataFrame(results)
        st.subheader("Benchmark Results")
        st.dataframe(df)

        fig = px.bar(df, x="Model", y=["Latency (s)", "Throughput (tokens/s)"], barmode='group', title="LLM Performance Metrics")
        st.plotly_chart(fig, use_container_width=True)