#!/bin/bash

# Development startup script for Linux/macOS

echo "Starting Semantic Chunking RAG Development Environment"
echo "=================================================="

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Check if Milvus is running
echo -e "\n${YELLOW}Checking Milvus status...${NC}"
if ! docker ps --filter "name=milvus-standalone" --format "{{.Names}}" | grep -q "milvus"; then
    echo -e "${YELLOW}Starting Milvus...${NC}"
    docker-compose up -d etcd minio milvus
    echo -e "${YELLOW}Waiting for Milvus to be ready...${NC}"
    sleep 30
else
    echo -e "${GREEN}Milvus is already running${NC}"
fi

# Function to cleanup on exit
cleanup() {
    echo -e "\n${YELLOW}Stopping services...${NC}"
    kill $BACKEND_PID $FRONTEND_PID 2>/dev/null
    exit 0
}

trap cleanup SIGINT SIGTERM

# Start backend
echo -e "\n${YELLOW}Starting Backend...${NC}"
cd backend
if [ ! -d "venv" ]; then
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
else
    source venv/bin/activate
fi
uvicorn app.main:app --reload --port 8000 &
BACKEND_PID=$!
cd ..

# Start frontend
echo -e "${YELLOW}Starting Frontend...${NC}"
cd frontend
if [ ! -d "node_modules" ]; then
    npm install
fi
npm run dev &
FRONTEND_PID=$!
cd ..

echo -e "\n${CYAN}==================================================${NC}"
echo -e "${GREEN}Development servers started!${NC}"
echo -e "Backend:  ${NC}http://localhost:8000"
echo -e "Frontend: ${NC}http://localhost:3000"
echo -e "API Docs: ${NC}http://localhost:8000/docs"
echo -e "\n${YELLOW}Press Ctrl+C to stop all services${NC}"

# Wait for processes
wait

