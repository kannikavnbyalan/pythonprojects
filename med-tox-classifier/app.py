from flask import Flask, request, render_template, redirect, url_for
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

# Ensure the 'uploads' directory exists
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load the saved model.  Keep this outside the route for efficiency.
try:
    model = tf.keras.models.load_model('mobilenetv2_model_combined_datasets.keras')
except Exception as e:
    print(f"Error loading the model: {e}")
    # Consider a more robust error handling strategy here, like logging or
    # displaying an error message to the user if this were a web application.
    model = None  # Set model to None to prevent further errors
# Define the labels for medicinal and toxic plants.  Good practice to define these once.
medicinal_labels = ["aloe vera", "amla", "amruta_balli", "arali", "ashoka", "ashwagandha"]
toxic_labels = ["castor_oil", "dieffenbachia", "foxglove", "lilies", "lily_of_the_valley", "oleander"]
class_labels = medicinal_labels + toxic_labels  # Combine labels


# Function to preprocess an image.  This is good as a separate utility function.
def preprocess_image(img_path, target_size=(224, 224)):
    """
    Loads, resizes, and preprocesses an image for model prediction.

    Args:
        img_path (str): Path to the image file.
        target_size (tuple, optional): The desired size of the image (width, height).
            Defaults to (224, 224).

    Returns:
        numpy.ndarray: The preprocessed image as a NumPy array, ready for the model.
                       Returns None on error.
    """
    try:
        img = image.load_img(img_path, target_size=target_size)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        return img_array
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None  # Important: Return None on error

# Function to predict and get the category
def predict_category(img_path):
    """
    Predicts whether a plant is medicinal or toxic based on an image.

    Args:
        img_path (str): Path to the image file.

    Returns:
        str: A string describing the prediction, or an error message.
             Returns a specific error message if the model failed to load,
             if there was an issue with image preprocessing, or any other error during prediction.
    """
    if model is None:
        return "Error: Model not loaded."  # Handle the case where the model didn't load

    img_array = preprocess_image(img_path)
    if img_array is None:
        return "Error: Failed to preprocess the image."  # Handle preprocessing failure

    try:
        predictions = model.predict(img_array)
        predicted_class = np.argmax(predictions, axis=1)[0]

        if predicted_class < len(medicinal_labels):
            return f"Medicinal: {class_labels[predicted_class]}"
        else:
            return f"Toxic: {class_labels[predicted_class]}"
    except Exception as e:
        return f"Error during prediction: {e}"  # Handle any error during prediction

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    """
    Handles file uploads and plant category prediction.

    Returns:
        str: Rendered HTML content (either the upload form or the result page).
    """
    if request.method == 'POST':
        # Check if the post request has the file part
        if 'file' not in request.files:
            return render_template('upload.html', error='No file part')
        file = request.files['file']
        # If the user does not select a file, the browser submits an
        # empty file without a filename.
        if file.filename == '':
            return render_template('upload.html', error='No selected file')
        if file:
            try:
                # Save the file to the uploads folder
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
                file.save(file_path)

                # Make the prediction
                prediction = predict_category(file_path)

                # Remove the file after prediction
                os.remove(file_path)

                # Render the result template with the prediction
                return render_template('result.html', prediction=prediction)
            except Exception as e:
                # Handle any exceptions that occur during file saving or prediction
                return render_template('upload.html', error=f'An error occurred: {e}')
    # If it's a GET request, render the upload form
    return render_template('upload.html')

if __name__ == '__main__':
    app.run(debug=True)
