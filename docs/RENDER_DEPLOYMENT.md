# Render Deployment Guide

This guide will help you deploy the Topic Classification API to Render, which offers a generous free tier perfect for educational projects.

## Why Render?

- **Free Tier Available**: 750 hours/month of free usage
- **Easy Setup**: Simple deployment from GitHub
- **SSL Included**: Automatic HTTPS certificates
- **Custom Domains**: Support for custom domains
- **Auto-Deploy**: Automatic deployments on git push
- **No Credit Card Required**: For the free tier

## Prerequisites

- Render account (free at https://render.com)
- GitHub account
- The lightweight text classification project

## Step 1: Prepare Your Project

### 1.1 Initialize Git Repository

```bash
cd lightweight-text-classification
git init
git add .
git commit -m "Initial commit - Lightweight text classification API"
```

### 1.2 Create GitHub Repository

1. Go to https://github.com
2. Click "New repository"
3. Name it: `lightweight-text-classification`
4. Make it public (recommended for educational projects)
5. Click "Create repository"

### 1.3 Push to GitHub

```bash
git remote add origin https://github.com/YOUR_USERNAME/lightweight-text-classification.git
git branch -M main
git push -u origin main
```

Replace `YOUR_USERNAME` with your actual GitHub username.

## Step 2: Prepare for Render Deployment

### 2.1 Update requirements.txt for Production

Ensure your requirements.txt includes all dependencies:
```txt
torch==2.1.0
fastapi==0.104.1
uvicorn[standard]==0.24.0
pydantic==2.5.0
pandas==2.1.3
numpy==1.26.2
scikit-learn==1.3.2
matplotlib==3.8.2
seaborn==0.13.0
jupyter==1.0.0
datasets==2.14.6
python-multipart==0.0.6
nltk==3.8.1
pyarrow<14.0.0
```

### 2.2 Optimize Dockerfile for Render

Update your Dockerfile to be production-ready:

```dockerfile
# Use Python 3.10 slim image as base
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code
COPY src/ ./src/
COPY models/ ./models/

# Create necessary directories
RUN mkdir -p data/processed results

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')" || exit 1

# Run the application
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "$PORT"]
```

Note the change from hardcoded port 8000 to `$PORT` environment variable (Render uses this).

### 2.3 Create .env.example File

Create a `.env.example` file for documentation:

```bash
# Example environment variables
# PORT=8000  # Render sets this automatically
```

### 2.4 Update .gitignore

Ensure `.gitignore` excludes unnecessary files:

```gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual Environment
venv/
env/
ENV/
.venv

# Jupyter Notebook
.ipynb_checkpoints/
notebooks/

# Data files
data/raw/*.csv
data/processed/*.csv
data/processed/*.npy

# Results
results/*.png
results/*.json

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db

# Environment variables
.env
.env.local
```

## Step 3: Deploy to Render

### 3.1 Create Render Account

1. Go to https://render.com
2. Click "Sign Up"
3. Sign up with GitHub (recommended)
4. Authorize Render to access your repositories

### 3.2 Create New Web Service

1. Click "New +" button
2. Select "Web Service"
3. Connect your GitHub repository
4. Select `lightweight-text-classification` repository

### 3.3 Configure Build Settings

**Build and Deploy:**
- **Environment**: Docker
- **Docker Context**: `.`
- **Dockerfile Path**: `Dockerfile`

**Runtime:**
- **Instance Type**: Free (recommended for educational projects)
- **Region**: Choose region closest to your students

**Environment Variables:**
- Render automatically sets `PORT` environment variable
- No additional variables needed for this project

### 3.4 Advanced Configuration (Optional)

**Health Check Path:** `/health`

**Service Name:** `lightweight-text-api`

**Branch:** `main`

### 3.5 Deploy

Click "Create Web Service" and wait for deployment. This typically takes 2-5 minutes.

## Step 4: Test Your Deployed API

Once deployment is complete, Render will provide a URL like:
`https://lightweight-text-api.onrender.com`

### Test Health Endpoint
```bash
curl https://lightweight-text-api.onrender.com/health
```

### Test Prediction Endpoint
```bash
curl -X POST https://lightweight-text-api.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The basketball team won the championship game."}'
```

### Access API Documentation
Visit: `https://lightweight-text-api.onrender.com/docs`

## Step 5: Set Up Auto-Deploy

Render automatically deploys when you push to GitHub, but you can configure this:

1. Go to your service settings
2. Enable "Auto-Deploy"
3. Choose the branch to deploy from (usually `main`)

Now every time you push changes to GitHub, Render will automatically redeploy.

## Step 6: Monitor Your Service

### View Logs
- Go to your service in Render dashboard
- Click "Logs" tab
- Monitor startup logs, request logs, and errors

### Metrics
- Render provides CPU, memory, and response time metrics
- Check the "Metrics" tab in your service dashboard

### Alerts
- Set up email alerts for downtime
- Configure thresholds for CPU/memory usage

## Troubleshooting

### Build Fails

**Issue:** Docker build fails
**Solution:** 
- Check "Logs" tab for specific error
- Ensure Dockerfile is in root directory
- Verify all dependencies are in requirements.txt

### Service Crashes

**Issue:** Service starts but crashes
**Solution:**
- Check logs for startup errors
- Ensure model files are in the correct directory
- Verify port configuration (should use $PORT)

### Import Errors

**Issue:** Module import errors
**Solution:**
- Ensure all source files are copied in Dockerfile
- Check that directory structure is correct
- Verify Python path configuration

### Memory Issues

**Issue:** Out of memory errors
**Solution:**
- Free tier has 512MB RAM (sufficient for this project)
- If issues occur, consider upgrading to paid tier
- Optimize model size or batch processing

## Alternative: Deploy Without Docker

If Docker deployment seems complex, you can also deploy as a **Python** service:

### Python Service Deployment

1. In Render service configuration, choose "Python" instead of "Docker"
2. Set **Runtime Command**:
   ```
   pip install -r requirements.txt && uvicorn src.api.main:app --host 0.0.0.0 --port $PORT
   ```
3. This builds from scratch each time (slower but simpler)

## Cost Comparison

### Render Free Tier
- **Cost:** Free
- **Hours:** 750 hours/month
- **RAM:** 512MB
- **CPU:** Shared
- **Perfect for:** Educational projects, demos, testing

### Render Paid Tiers (if needed)
- **Starter:** $7/month (1GB RAM, better CPU)
- **Standard:** $25/month (2GB RAM, dedicated CPU)
- **Pro:** $125/month (4GB RAM, more resources)

## Best Practices

### 1. Optimize for Free Tier
- Keep dependencies minimal
- Use efficient data structures
- Implement proper cleanup
- Monitor resource usage

### 2. Handle Rate Limiting
- Free tier has usage limits
- Implement request rate limiting in FastAPI
- Add caching for repeated requests

### 3. Error Handling
- Graceful degradation for high load
- Proper error messages
- Logging for debugging

### 4. Security
- Use environment variables for sensitive data
- Implement proper input validation
- Add authentication if needed

## Continuous Deployment

### GitHub Integration

1. Enable GitHub integration in Render
2. Configure automatic deployments
3. Set up branch rules (deploy only from `main`)

### Pre-Deploy Hooks

You can add pre-deploy tests:
- Run unit tests before deployment
- Validate model files exist
- Check configuration files

## Scaling

If you need more resources:

1. Upgrade to paid tier
2. Add multiple instances (load balancing)
3. Implement caching layer
4. Use background workers for heavy tasks

## Maintenance

### Regular Updates
- Keep dependencies updated
- Monitor for security vulnerabilities
- Update Python and libraries regularly

### Monitoring
- Set up uptime monitoring
- Configure alerting
- Review logs regularly

### Backups
- Back up model files
- Save important configurations
- Document deployment settings

## Summary

Render provides an excellent free tier for educational projects:

✅ **Free tier available** - 750 hours/month
✅ **Easy deployment** - Simple GitHub integration
✅ **Automatic HTTPS** - SSL certificates included
✅ **Custom domains** - Available on paid tier
✅ **Auto-deploy** - Automatic deployment on git push
✅ **Monitoring** - Built-in logs and metrics

This makes it perfect for educational projects where students can deploy their work without any cost and with minimal setup effort.
