# smell-ai

A small machine learning project that predicts what a molecule smells like, plus a simulated electronic nose that tells six smells apart.

I built it from the OpenPOM dataset to see how far a simple model gets on smell prediction. The idea comes from the Google Research paper on a "principal odor map". My version uses a much simpler model, and it runs on an ordinary laptop or in Google Colab with no GPU.

## What it does

**Smell model.** You give it a molecule written as a SMILES string. RDKit turns the molecule into a fingerprint, which is a count of the small chemical fragments around each atom. A random forest then predicts which of 138 smell words apply to it, such as fruity, minty or smoky. It was trained on 4,983 molecules labelled by perfume experts.

**Simulated nose.** There is no hardware here. Eight fake gas sensors each react differently to four properties of a molecule: its size, how oil-loving it is (logP), and how many oxygen and sulfur atoms it has. Each of six smells (coffee, vanilla candle, mint, lemon, banana and wood smoke) is a short list of real aroma molecules. I sniff each smell 200 times with random noise and humidity, then train a second random forest to name the smell from the 8 sensor readings.

**Putting them together.** The nose names the sample first. That smell's molecules then go to the smell model, which describes them in words. A real gas sensor only gives electrical readings, so this order is how the two parts would work together with real hardware.

## Results

| Part | Result |
|---|---|
| Smell model | 0.861 ROC-AUC on molecules held out from training (0.5 is guessing, 1 is perfect) |
| Nose | 97.7% accuracy on new sniffs |

Example output from `test_app.py`:

```
coffee          -> nose says coffee          | smell model: sweet, spicy, nutty, phenolic, roasted
vanilla candle  -> nose says vanilla candle  | smell model: sweet, vanilla, spicy, floral, creamy
mint            -> nose says mint            | smell model: herbal, woody, mint, sweet, green
lemon           -> nose says lemon           | smell model: sweet, woody, herbal, floral, citrus
banana          -> nose says banana          | smell model: fruity, sweet, green, apple, floral
wood smoke      -> nose says wood smoke      | smell model: sweet, phenolic, spicy, vanilla, smoky
6/6 correct
```

## Limits

The nose score is high because the nose is tested on the same simulator it learned from. A real sensor is noisier and would score lower.

The smell model score is the more meaningful one, since it is measured on molecules the model never saw. Even so, I tested on a single random 80/20 split, so the number could move a little with a different split.

The molecule lists for the six smells are my own picks of well-known aroma compounds. They are not measured gas mixtures.

## How to run it

You need Python 3.10 or newer. The simplest route is the notebook `smell_ai.ipynb`. It writes the project files itself, so run the cells from top to bottom in Google Colab, or in VS Code with the Colab extension. I ran it that way because RDKit was blocked on my laptop.

To run the scripts yourself:

```
pip install -r requirements.txt
python smell_model.py     # downloads the dataset, trains the smell model
python train_nose.py      # trains the nose
python test_app.py        # runs all six smells through the pipeline
streamlit run app.py      # opens the app in the browser
```

`smell_model.py` downloads the dataset on its first run, so it needs an internet connection.

## Files

- `smell_ai.ipynb`: the whole project as one notebook, with outputs
- `smell_model.py`: fingerprints, training, and `describe()` for a list of molecules
- `sensor.py`: the 8 simulated gas sensors
- `train_nose.py`: trains the nose
- `samples.json`: the six smells and their molecules
- `test_app.py`: end-to-end check without a browser
- `app.py`: Streamlit app where you pick a smell and press Sniff

## Ideas for next

- Add more smells and see how the nose accuracy changes.
- Raise the sensor noise and measure how fast the accuracy drops.
- Swap `sensor.py` for readings from a real gas sensor such as the BME688.
- Compare against the graph neural network in OpenPOM.

## Credits

The idea and the data come from Lee et al., "A principal odor map unifies diverse tasks in olfactory perception", Science (2023). The dataset is the curated GoodScents and Leffingwell set distributed with [OpenPOM](https://github.com/ARY2260/openpom) (MIT licence). This repo uses only that dataset and its own, simpler model.



