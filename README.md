# Lightweight Text Classification Project

A complete end-to-end Deep Learning project for news topic classification using a simple neural network. This project is designed to run smoothly on computers with 8GB RAM and teaches the complete ML pipeline from data to deployment.

## 🚀 Quick Start (Start Here!)

### Easiest Way - Use the Startup Script

**Windows Users:**
```bash
# Just double-click this file in the project directory
start.bat
```

**Linux/Mac Users:**
```bash
chmod +x start.sh
./start.sh
```

### Manual Setup (5 minutes)

Follow these steps to get the project running in 10-15 minutes:

#### 1. Navigate to Project Directory
```bash
cd lightweight-text-classification
```

#### 2. Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate  # On Windows
```

#### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

#### 4. Run Notebooks (Complete Pipeline)
```bash
jupyter notebook notebooks/01_data_exploration.ipynb
# After completing first notebook:
jupyter notebook notebooks/02_training.ipynb
```

**Total Time:** 10-15 minutes (5 min data exploration + 2-5 min training)

#### 5. Test the API
```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
# Visit http://localhost:8000/docs in your browser
```

**That's it!** Your complete ML pipeline is running. For deployment to Render, see the Deployment section below.

---

## Project Overview

**Project:** Topic Classification using Simple Neural Network
**Goal:** Teach students complete Deep Learning pipeline with minimal hardware requirements
**Tech Stack:**
- Deep Learning: PyTorch Simple Neural Network with Embeddings
- API: FastAPI
- Deployment: Hugging Face Spaces (Docker)
- Data: AG News dataset subset (2000 samples)

**Hardware Requirements:** 4GB RAM CPU (8GB recommended), runs smoothly on consumer laptops

**Dataset:** AG News subset (2000 news articles, 4 categories: World, Sports, Business, Sci/Tech)

## Why This Project?

This lightweight version was created because the original DistilBERT project (66M parameters) was too heavy for 8GB RAM laptops. This project teaches all the same concepts but with:

- **Only 200K parameters** (vs 66M for DistilBERT)
- **2-5 minute training time** (vs 45-90 minutes)
- **<2GB RAM usage** (vs 4GB+)
- **Same learning outcomes**: Data cleaning, feature engineering, neural networks, API development, deployment

## Project Structure

```
lightweight-text-classification/
├── data/
│   ├── raw/                    # Original dataset
│   └── processed/              # Cleaned and processed data
├── models/                    # Trained model checkpoints
├── notebooks/                 # Jupyter notebooks
│   ├── 01_data_exploration.ipynb
│   └── 02_training.ipynb
├── src/
│   ├── api/                   # FastAPI application
│   ├── models/                # Model definitions
│   ├── preprocessing/         # Data processing
│   └── utils/                 # Helper functions
├── Dockerfile                 # Container configuration
├── docker-compose.yml         # Docker orchestration
├── requirements.txt          # Python dependencies
└── README.md                  # This file
```

## Detailed Setup Instructions

### Step-by-Step Guide with Troubleshooting

#### 1. Navigate to Project Directory
```bash
cd lightweight-text-classification
```

#### 2. Create Virtual Environment
```bash
python -m venv venv
```

#### 3. Activate Virtual Environment
**On Windows:**
```bash
venv\Scripts\activate
```

**On Linux/Mac:**
```bash
source venv/bin/activate
```

**You'll know it's activated when you see `(venv)` at the beginning of your command prompt.**

#### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

**If you encounter the pyarrow error:**
```bash
pip install "pyarrow<14.0.0"
```

#### 5. Verify Installation
```bash
python -c "import torch; import fastapi; print('All dependencies installed successfully!')"
```

## Usage Guide

### Phase 1: Data Exploration (5 minutes)
1. Open Jupyter Notebook:
   ```bash
   jupyter notebook notebooks/01_data_exploration.ipynb
   ```

2. Run all cells in order to:
   - Download the AG News dataset (2000 samples)
   - Explore data distribution
   - Visualize class balance
   - Save the dataset for processing

**Expected time:** 5 minutes

### Phase 2: Model Training (2-5 minutes)
1. Open the training notebook:
   ```bash
   jupyter notebook notebooks/02_training.ipynb
   ```

2. Run all cells in order to:
   - Split data into train/validation/test sets
   - Build vocabulary and tokenize text
   - Create the simple neural network
   - Train the model (watch it train in real-time!)
   - Evaluate on test set
   - Save the trained model

**Expected time:** 2-5 minutes on CPU

### Phase 3: Test the API (5 minutes)
1. Start the FastAPI server:
   ```bash
   uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
   ```

2. Open your browser and go to:
   ```
   http://localhost:8000/docs
   ```

3. Try the `/predict` endpoint with sample text

**Expected time:** 5 minutes

### Docker Deployment
Build and run the Docker container:
```bash
docker build -t lightweight-text-api .
docker run -p 8000:8000 lightweight-text-api
```

## API Endpoints

### POST /predict
Classify a single news article:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "Your news article text here"}'
```

### POST /predict_batch
Classify multiple news articles:
```bash
curl -X POST "http://localhost:8000/predict_batch" \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Article 1", "Article 2", "Article 3"]}'
```

### GET /health
Health check endpoint:
```bash
curl http://localhost:8000/health
```

## Model Performance

The trained simple neural network achieves approximately:
- **Accuracy:** 75-85% on test set
- **Training time:** 2-5 minutes on CPU
- **Inference time:** <10ms per request
- **Model size:** ~1MB

## Deployment

### Render (Recommended - Free Tier)
Render offers a generous free tier (750 hours/month) perfect for educational projects.

1. **Prepare GitHub Repository**
   ```bash
   cd lightweight-text-classification
   git init
   git add .
   git commit -m "Initial commit"
   # Create repository on GitHub and push
   ```

2. **Deploy to Render**
   - Create account at https://render.com
   - Create new "Web Service"
   - Connect your GitHub repository
   - Choose "Docker" environment
   - Deploy with default settings

3. **Access Your API**
   - Render provides a URL like `https://your-service.onrender.com`
   - Visit `https://your-service.onrender.com/docs` for API documentation

**See `docs/RENDER_DEPLOYMENT.md` for detailed instructions.**

### Hugging Face Spaces (Alternative)
Hugging Face Spaces Docker requires a paid plan for full functionality. Render is recommended for free deployment.

### Local Docker
```bash
# Build and run
docker-compose up --build

# Or use Docker directly
docker build -t lightweight-text-api .
docker run -p 8000:8000 lightweight-text-api
```

## Learning Outcomes

This project teaches:
- **Data Processing:** Text cleaning, tokenization, vocabulary building
- **Feature Engineering:** Word embeddings, sequence padding
- **Deep Learning:** Neural networks, embeddings, training loops
- **API Development:** FastAPI, RESTful services, input validation
- **Deployment:** Docker, containerization, cloud deployment
- **MLOps Basics:** Model versioning, testing, monitoring

## Key Features

### Lightweight Architecture
- **Simple Neural Network:** 200K parameters (vs 66M for DistilBERT)
- **Fast Training:** 2-5 minutes on CPU
- **Memory Efficient:** Uses <2GB RAM
- **Portable:** Runs on any laptop with 4GB+ RAM

### Complete Pipeline
- **Data Collection:** Small subset (2000 samples)
- **Preprocessing:** Custom text processor with vocabulary
- **Model Training:** Simple feedforward network with embeddings
- **API Development:** FastAPI with validation
- **Deployment:** Docker and Hugging Face Spaces

### Educational Value
- **Same Concepts:** Teaches embeddings, neural networks, training
- **Faster Iteration:** Quick experiments and modifications
- **Better Understanding:** Simpler architecture = easier to understand
- **Production Ready:** Complete deployment pipeline

## Comparison with Original Project

| Feature | DistilBERT Project | Lightweight Project |
|---------|-------------------|---------------------|
| Parameters | 66M | 200K |
| Training Time | 45-90 min | 2-5 min |
| RAM Usage | 4GB+ | <2GB |
| Dataset Size | 127K samples | 2K samples |
| Accuracy | 92-94% | 75-85% |
| Complexity | High | Low-Medium |
| Learning Curve | Steep | Moderate |

## Troubleshooting Guide

### Common Issues and Solutions

#### Issue 1: PyArrow Import Error
**Error:** `AttributeError: module 'pyarrow' has no attribute 'PyExtensionType'`

**Solution:**
```bash
pip install "pyarrow<14.0.0"
```

#### Issue 2: Virtual Environment Not Activating
**Error:** Commands fail with "module not found"

**Solution:**
- Make sure you see `(venv)` at the start of your command prompt
- On Windows, use: `venv\Scripts\activate`
- If activation fails, try creating a new venv

#### Issue 3: Port Already in Use
**Error:** `Address already in use` when starting API

**Solution:**
```bash
# Use a different port
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8001
```

#### Issue 4: Model Not Found
**Error:** API returns "Model not available"

**Solution:**
- Ensure you've completed the training notebook first
- Check that model files exist in the `models/` directory
- The API will fall back to demo mode if model is missing

#### Issue 5: Jupyter Notebook Won't Open
**Error:** Browser doesn't open Jupyter

**Solution:**
```bash
# Try starting with no browser
jupyter notebook --no-browser
# Then copy the URL that appears in terminal
```

## Verification Checklist

After completing the setup, verify each step:

### ✅ Environment Setup
- [ ] Virtual environment created
- [ ] Virtual environment activated (you see `(venv)`)
- [ ] All dependencies installed without errors
- [ ] Can import torch and fastapi in Python

### ✅ Data Processing
- [ ] First notebook runs successfully
- [ ] Dataset downloaded (2000 samples)
- [ ] Data saved to `data/raw/news_subset.csv`

### ✅ Model Training
- [ ] Second notebook runs successfully
- [ ] Model trains without errors
- [ ] Test accuracy achieved (75-85%)
- [ ] Model files saved to `models/` directory

### ✅ API Functionality
- [ ] FastAPI starts without errors
- [ ] Can access http://localhost:8000/docs
- [ ] `/health` endpoint returns healthy status
- [ ] `/predict` endpoint works with sample text

### ✅ Deployment Ready
- [ ] Docker builds successfully
- [ ] All files are in correct directories
- [ ] GitHub repository is ready for Render deployment

## Next Steps

After completing this project, students can:

1. **Experiment with Architecture:** Try different network architectures
2. **Improve Performance:** Add more layers, different embeddings
3. **Scale Up:** Gradually increase dataset size
4. **Advanced Models:** Move to DistilBERT when hardware allows
5. **Production Features:** Add monitoring, logging, caching

## Contributing

This is an educational project. Feel free to fork and modify for learning purposes.

## License

MIT License - feel free to use this project for educational purposes.

## Acknowledgments

- AG News dataset from Hugging Face
- PyTorch framework
- FastAPI framework
- Original DistilBERT project structure inspiration

## Conclusion

This lightweight project provides the same educational value as the original but is accessible to students with limited hardware. It teaches all the essential Deep Learning concepts while being practical and runnable on standard laptops.
