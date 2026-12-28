# Leaf disease classification

Upload a pepper, potato or tomato leaf to see which of 15 labels the MobileNet model ranks highest. The Streamlit interface displays the original image, predicted label and model score.

## Try the sample

From the project root, install the dependencies in an isolated Python environment.

```sh
python -m pip install -r requirements.txt
python -m streamlit run src/streamlit_app.py
```

Choose the JPG in [src](src/) or upload a PNG or JPEG of your own.

![Sample leaf from the repository](src/0faca7fe-7254-4dfa-8388-bbc776338c9c___RS_Early.B%207929.JPG)

## Follow a prediction

[The app](src/streamlit_app.py) resizes the image to 224 × 224 pixels, divides pixel values by 255 and selects the highest output from the [saved model](models/). The score measures model confidence. A crop or condition outside the training labels will still receive one of those labels.

See [training](src/train_mobilenet.py) and [evaluation](src/evaluate_model.py) for the experiment code.
