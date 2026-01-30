# Training an AI Model for a Coral Dev Board

```bash
scp -i /path/to/mykey.pem -r . ubuntu@<PUBLIC_IP>:/home/ubuntu/heron_classifier
```

```bash
scp -i /Users/mike.bookham/Downloads/mbookham.pem -r . mbookham@20.123.85.244:/home/mbookham/heron_classifier
```

```bash
ssh -i /Users/mike.bookham/Downloads/mbookham.pem mbookham@20.123.85.244
```


## Python Environment (Ubuntu 24.04)

Create a clean venv (strongly recommended):

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install tensorflow==2.16.2 tensorflow-hub pillow matplotlib
```

## 🧠 The Training Script (train.py)

See the contents of the file `train.py`

## 🏃 Run the Training

From the project directory:

```bash
python train.py
```

Outputs:
```text
heron_int8.tflite
labels.txt
```
These are ready for your application.


## 🧩 Final Coral Step (Once)

On Ubuntu or the Coral board:
```bash
curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg | sudo gpg --dearmor -o /usr/share/keyrings/coral-edgetpu.gpg && \
echo "deb [signed-by=/usr/share/keyrings/coral-edgetpu.gpg] https://packages.cloud.google.com/apt coral-edgetpu-stable main" | sudo tee /etc/apt/sources.list.d/coral-edgetpu.list > /dev/null && \
sudo apt-get update && \
sudo apt-get install -y edgetpu-compiler
```

```bash
edgetpu_compiler --version
```

```bash
edgetpu_compiler heron_int8.tflite
```

You’ll get:

```text
heron_int8_edgetpu.tflite
```
👉 This is the file your Coral Dev Board should load.

```bash
scp -i ~/Downloads/mbookham.pem mbookham@20.123.85.244:/home/mbookham/heron_classifier/heron_int8_edgetpu.tflite ~/Downloads/
```



