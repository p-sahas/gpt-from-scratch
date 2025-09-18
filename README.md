# GPT from Scratch

This project is a hands-on implementation of a Generative Pre-trained Transformer (GPT) model, built from scratch. It is based on the educational video series "Let's build GPT: from scratch, in code, spelled out." by Andrej Karpathy.

## About the Project

This project is an attempt to understand the inner workings of a GPT model by implementing one from the ground up in Python. The code is written to be as clear and educational as possible, following the structure and concepts presented in Andrej Karpathy's video.

### Features

*   **Bigram Model:** A simple baseline model to understand the concept of language modeling.
*   **GPT Model:** A more advanced implementation of the GPT architecture, including:
    *   Self-attention mechanism
    *   Multi-head attention
    *   Transformer blocks
    *   Positional encoding
    *   Layer normalization
    *   Residual connections

## How to Run

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/p-sahas/gpt-from-scratch.git
    cd gpt-from-scratch
    ```

2.  **Install dependencies:**
    It is recommended to use a virtual environment.
    ```bash
    pip install torch numpy jupyter
    ```

3.  **Run the models:**
    *   **For the step-by-step Jupyter Notebook:**
        ```bash
        jupyter notebook gpt-dev.ipynb
        ```
    *   **To run the Python scripts directly:**
        ```bash
        python bigram.py
        
        # or, for the more advanced version:
        # Note: This version is more computationally intensive and will take longer to run.
        python bigram_v2.py
        ```

## Files

*   `gpt-dev.ipynb`: A Jupyter Notebook containing the step-by-step development of the GPT model. This is the main file to follow along with the video.
*   `bigram.py`: A Python script for the simple bigram language model.
*   `bigram_v2.py`: An improved version of the bigram model, incorporating more features.
*   `data/`: A directory containing the training data.
*   `LICENSE`: The MIT License file.
*   `README.md`: This file.

## Credits

A huge thank you to Andrej Karpathy for his clear and detailed explanation of the GPT architecture and implementation. This project would not have been possible without his video series.

*   **Andrej Karpathy's YouTube Channel:** [https://www.youtube.com/@AndrejKarpathy](https://www.youtube.com/@AndrejKarpathy)
*   **Original Video:** [Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY)

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.