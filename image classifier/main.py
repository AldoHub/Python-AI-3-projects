import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from keras.applications.mobilenet_v2 import (
    preprocess_input,
    decode_predictions,
    MobileNetV2,
)
from PIL import Image
from matplotlib.pylab import plt


def load_model():
    model = MobileNetV2(weights='imagenet')
    return model

IMAGE_SHAPE = (224, 224)


def preprocess_image(image):
    img = np.array(image)
    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img)
    #img = np.expand_dims(img, axis=0)
   
    return img


def classify_image(model, image):
    try:
       #preprocess the image
       processed_image = preprocess_image(image)
       processed_image.shape

       # TODO ... CHECK PROCESSED IMAGE
       #processed_image = np.array(processed_image)/255.0
       processed_image = np.array(processed_image)
       
       #st.write(f"Output: {processed_image}")
       #Add a batch dimension with np.newaxis
       process_image_expended_dim = processed_image[np.newaxis, ...]
       process_image_expended_dim.shape
       
       result = model.predict(process_image_expended_dim)
       result.shape

       predicted_class = tf.math.argmax(result[0], axis=-1)
       predicted_class
       
       labels_path = tf.keras.utils.get_file('ImageNetLabels.txt','https://storage.googleapis.com/download.tensorflow.org/data/ImageNetLabels.txt')
       labels_path
       
       imagenet_labels = np.array(open(labels_path).read().splitlines())
       imagenet_labels

      
       #st.write(f"Predictions: {predictions}")
       #get the top 3 predictions associated with the image
       decoded_predictions = decode_predictions(result, top=10)[0]
       return  decoded_predictions 
    
    
    
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return None
    

def main():
    st.set_page_config(page_title="OpenCV Image Classification", page_icon="📷", layout="centered")
    st.title("OpenCV Image Classification")
    st.write("This is a simple image classification app using OpenCV and MobileNetV2.")

    #keep the model loaded in memory
    @st.cache_resource
    def load_cached_model():
        return load_model()
    
    #access the model using the cached version
    model = load_cached_model()

    uploaded_file = st.file_uploader("Upload an image...", type=["png", "jpg", "jpeg"])
    if uploaded_file is not None:
        #show the uplaoded image
        image = st.image(
            uploaded_file, caption="Uploaded Image", width='stretch'
        )

        btn = st.button("Classify Image")

        #if the button is clicked, classify the image
        if(btn):
            with st.spinner("Classifying Image..."):
                image = Image.open(uploaded_file)
                predictions = classify_image(model, image)

                if(predictions):
                    st.subheader("Predictions")
                    #loop through the predictions and display them
                    for _, label, score in predictions: 
                        st.write(f"**{label}**: {score :.2%}")


if __name__ == "__main__":
    main()

#streamlit run main.py
#if theres an error "The name tf.get_default_graph is deprecated. Please use tf.compat.v1.get_default_graph instead" try to update keras --- pip install --upgrade keras