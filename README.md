<!-- # End-to-end automatic speech recognition (ASR) using 1D convolutional neural network

This is an application written in Python that translates human voice to text. It uses the deep learning toolkit [TensorFlow](https://www.tensorflow.org/tutorials/images/cnn) to create and train a convolutional neural network. Unlike hidden Markov models (HMM), this application uses letters (graphemes) to train the network instead of phonetic transcriptions (phonemes). This application was built as a part of my senior capstone project at Youngstown State University.

## Digitizing analog waves

First step in speech processing is converting analog audio waves into digital data. Therefore, it first transforms the speech signal into a power spectrum. A power spectrogram is a 2-D array of the size `(x, y)` where `x` = length of audio and `y` = mel size. To transform audio files into power spectrogram, `librosa` was used. [Librosa](https://librosa.org/doc/latest/index.html) is a python library built for music and audio analysis. 

![](assets/hello-spect.png)

![](assets/spect.png)
<br>
Fig: 2-D array transformation for the spectrogram

## Connectionist Temporal Classification (CTC)

![](assets/ctc.png)

- There needs to be an equal number of input `x`'s and output `y`'s.

**Problem:** Most of the time, input `x` is a lot larger than the output text `y`. This is generally the case when the audio sample is too long with too many pauses in it but the actual text is only a few words.

**Solution:** Collapse repeated characters not separated by blank into on character.

`ttt_h_eee___ ___qqq __`
The above output is equivalent to `The q`.

## Training (speech recognition)

A convolutional neural network of 29 classes was created. CTC Greedy decoding was used to decode and predict the output. The weights were stored during the training process as checkpoints which were accessed during the testing process to decode the `test` audio samples. Finally to analyze the statistics, Letter Edit Distance (LED) and Word Edit Distance (WED) were calculated to determine the accuracy.

The [LibriSpeech](http://www.openslr.org/12) ASR corpus extracted from OpenSLR was used to train and test the network. It provided 1000 hours of audio with perfectly aligned audio transcript.

After the model ran on the test data from LibriSpeech dataset, the following results were obtained.

![](assets/result.png)

![](assets/figure.png)

## Testing (live recording)

For live recording, `PyAudio` was used to record the speech and then it was transformed into Power Spectrogram fragments. Finally, decoding was done using CTC Greedy Decoder and the raw string was converted into a sentence structure.

## Reference

Based on the Wav2Letter model developed at Facebook AI Research (https://github.com/facebookresearch/wav2letter), (https://arxiv.org/pdf/1609.03193.pdf).
 -->


# 🗣️ Speech-to-Text Using Deep Learning (TensorFlow)

This Python application converts **human voice into text** using a **Convolutional Neural Network (CNN)** trained with **TensorFlow**.  
Unlike traditional Hidden Markov Models (HMM) that rely on phonemes, this project uses **grapheme-based training** (letters directly).  
It was developed as part of a **Senior Capstone Project** at **Youngstown State University**.

---

## 🎧 Step 1: Digitizing Speech

The first step in speech processing is converting **analog audio waves** into **digital representations** that can be understood by a neural network.

We transform raw audio into a **power spectrogram** — a 2D representation showing how energy (power) varies over time and frequency.


Each spectrogram is a 2D array with:
- `x` → time (length of the audio)
- `y` → mel-frequency bins (frequency scale)

This transformation is done using **[Librosa](https://librosa.org/doc/latest/index.html)**, a Python library for audio and music analysis.

---

## 🔠 Step 2: Understanding CTC (Connectionist Temporal Classification)

CTC helps the model align **variable-length audio inputs** with **shorter text outputs**.

### 🧩 Problem:
In speech, the number of input frames (audio chunks) is much larger than the number of output characters.

Example:  
Audio input = thousands of time steps  
Transcript = just a few words

### 💡 Solution:
CTC collapses repeated characters and ignores blanks between them.

Example:


This method allows the network to handle sequences of varying lengths without explicit alignment.

---

## 🧠 Step 3: Model Architecture & Training

A **Convolutional Neural Network (CNN)** with **29 output classes** (A–Z plus space and blank tokens) was trained using the **CTC loss function**.

**Key Features:**
- **Framework:** TensorFlow  
- **Dataset:** [LibriSpeech ASR Corpus](http://www.openslr.org/12)  
  - Contains over **1000 hours** of transcribed English speech  
- **Training Output:** Model checkpoints (weights) saved for reuse  
- **Decoding:** CTC Greedy Decoder  
- **Evaluation Metrics:**  
  - **Letter Edit Distance (LED)**  
  - **Word Edit Distance (WED)**  

Both metrics measure how accurately the model predicts text compared to the ground truth.

---

## 🎙️ Step 4: Testing with Live Audio

Live testing was performed using **[PyAudio](https://people.csail.mit.edu/hubert/pyaudio/)** to record speech in real-time.  
The recorded audio is:
1. Transformed into power spectrogram fragments  
2. Decoded using the trained CTC model  
3. Converted into readable text output  


---

## 📈 Results Summary

After testing on the **LibriSpeech** dataset:
- The model successfully recognized continuous speech.
- Quantitative accuracy was measured via **Edit Distances**.
- The CNN + CTC approach proved effective for grapheme-level speech recognition.

---

## 🧩 References

- Facebook AI Research — [Wav2Letter Model](https://github.com/facebookresearch/wav2letter)  
- Original Paper: [Wav2Letter: An End-to-End ConvNet-based Speech Recognition System](https://arxiv.org/pdf/1609.03193.pdf)  
- [TensorFlow CNN Tutorial](https://www.tensorflow.org/tutorials/images/cnn)  
- [Librosa Audio Library](https://librosa.org/doc/latest/index.html)  
- [LibriSpeech Dataset](http://www.openslr.org/12)  

---

## 🧰 Tech Stack

| Component | Description |
|------------|-------------|
| **Language** | Python |
| **Framework** | TensorFlow |
| **Audio Processing** | Librosa, PyAudio |
| **Model Type** | CNN + CTC (Connectionist Temporal Classification) |
| **Dataset** | LibriSpeech ASR Corpus |

---

## 🚀 How to Run

```bash
# Clone the repository
git clone https://github.com/<your-username>/speech-to-text-cnn.git
cd speech-to-text-cnn

# Install dependencies
pip install -r requirements.txt

# Train the model
python train.py

# Test on pre-recorded audio
python test.py --audio sample.wav

# Live speech recognition
python live_record.py

#This project is licensed under the MIT License — feel free to modify and build upon it