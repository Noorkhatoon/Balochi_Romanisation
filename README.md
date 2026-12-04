
# Arabic to Roman Balochi Transliteration
## Assignment 3 – Deep Learning

### Project Description
This project converts Arabic-script Balochi text into Roman Balochi
using the ByT5-Small pretrained transformer model.

### Dataset
- Original samples: 5000
- Training samples: 3999
- Validation samples: 500
- Testing samples: 500

### Model
- Pretrained Model: google/byt5-small
- Epochs: 5
- Maximum Source Length: 128
- Maximum Target Length: 128

### Evaluation Results
- BLEU Score: 59.09
- Character Error Rate: 0.0494
- Exact Matches: 113
- Test Samples: 500

### Result Files
- checkpoints/
- final_model/
- evaluation_results.csv
- test_predictions.csv
- training_validation_loss.png
- error_analysis.csv
- final_results_summary.csv

### Tools and Technologies
- Python
- Google Colab
- PyTorch
- Hugging Face Transformers
