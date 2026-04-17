import streamlit as st
from openai import OpenAI
import PyPDF2
import os
import io
from dotenv import load_dotenv

load_dotenv()

OPEN_AI_API_KEY = os.getenv("OPEN_AI_API_KEY")

#streamlit components
st.set_page_config(page_title="AI Resume Critiquer", page_icon="📄", layout="centered")

#page title
st.title("AI Resume Critiquer")

#page description
st.markdown("This is a simple app to help you critique your resume. It uses OpenAI's GPT-3 model to generate a critique of your resume.")

#page input
st.markdown("Please enter your resume in PDF format:")
resume = st.file_uploader("Upload your resume", type=["pdf", "txt"])
job_role = st.text_input("Enter your job role")

analyze_resume = st.button("Analyze Resume")


def extract_text_from_pdf(pdf_file):
    pdf_reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() + "\n"
    return text


def extract_text_from_file(uploaded_file):
    if(uploaded_file.type == "application/pdf"):
        return extract_text_from_pdf(io.BytesIO(uploaded_file.read())) #return text from pdf file
    return uploaded_file.read().decode("utf-8") #return text from txt file
    

if analyze_resume and resume:
    #read pdf file
    try:
        file_content = extract_text_from_file(resume)
        if not file_content.strip():
            st.error("Please upload a valid PDF file.")
            st.stop()

        #generate text
        prompt = f"""Please analyze the following resume and provide a critique of it. The resume is about {job_role}. Please provide a detailed critique of the resume, including any areas that need improvement. Please also provide any suggestions for improvements. Do not include any personal opinions or biases. Please provide your critique in a clear and concise manner. Do not include any unnecessary details. Please keep the critique as short as possible.
         
        Here is the resume: {file_content}"""

        #generate response
        client = OpenAI(api_key=OPEN_AI_API_KEY)
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an expert resume reviewer with years of experience in HR and recruitment."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
            max_tokens=1000,
        )

        st.markdown(f"### Critique")
        st.write(response.choices[0].message.content)


    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
        exit()





#run streamlit app with - streamlit run main.py
