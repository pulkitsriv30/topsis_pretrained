# TOPSIS for Text Sentence Similarity Model Selection
 
 ## Overview
 This project applies the TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution) decision-making method to select the best pre-trained model for Text Sentence Similarity.
 
 ## Assignment Details
 - Task: Text Sentence Similarity
 - Roll Number : 102303803
 - Name: Pulkit Srivastava
 
 ## Models Evaluated
 1.  USE (Universal Sentence Encoder)
 2.  SBERT (Sentence-BERT)
 3.  RoBERTa-STS
 4.  MiniLM
 5.  DistilBERT-STS
 
 ## Evaluation Criteria
 | Criterion | Description | Impact |
 |---|---|---|
 | Spearman Correlation | Correlation with human judgment | Higher is Better (+) |
 | Inference Time | Latency in milliseconds | Lower is Better (-) |
 | Model Size | Number of parameters (Millions) | Lower is Better (-) |
 | Cosine Accuracy | Accuracy based on cosine similarity | Higher is Better (+) |
 
 ## Results (Rankings)
 
 *Run the script `main.py` to generate the latest results and rankings.*
 
 ## Visualizations
 
 ### Rankings
 ![Rankings](rankings_graph.png)
 
 ### Metric Comparison
 ![Comparison](metrics_comparison.png)
 
 ## How to Run
 
 1.  Clone the repository.
 2.  Install dependencies:
     ```bash
     pip install pandas numpy matplotlib seaborn
     ```
 3.  Run the main script:
     ```bash
     python main.py
     ```
 4.  Results will be saved to `topsis_results.csv` and graphs will be generated.

---
## Colab Link 
https://colab.research.google.com/drive/1yDcHqVzWoJoyiQbdodqHEEJMSni782Rn?usp=sharing
