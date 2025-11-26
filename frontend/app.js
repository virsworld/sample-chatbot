/**
 * RAG Chatbot JavaScript
 * This file contains all the client-side logic for the chatbot interface
 */

// ==================== Configuration ====================
const API_BASE = 'http://localhost:8000';

// ==================== State ====================
let chatHistory = [];
let isProcessing = false;

// ==================== DOM Elements ====================
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const uploadStatus = document.getElementById('uploadStatus');
const chatMessages = document.getElementById('chatMessages');
const chatInput = document.getElementById('chatInput');
const sendButton = document.getElementById('sendButton');
const headerStats = document.getElementById('headerStats');
const docCount = document.getElementById('docCount');
const chunkCount = document.getElementById('chunkCount');
const documentsContainer = document.getElementById('documentsContainer');
const clearChatBtn = document.getElementById('clearChatBtn');

// ==================== Initialization ====================
document.addEventListener('DOMContentLoaded', () => {
    loadStats();
    loadDocuments();
    setupEventListeners();
});

// ==================== Event Listeners ====================
function setupEventListeners() {
    // File upload - click to open file dialog
    uploadArea.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', handleFileSelect);
    
    // Drag and drop functionality
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });
    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFile(files[0]);
        }
    });

    // Chat input - Enter key to send (Shift+Enter for new line)
    chatInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });
    
    // Auto-resize textarea as user types
    chatInput.addEventListener('input', () => {
        chatInput.style.height = 'auto';
        chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + 'px';
    });

    // Send button click
    sendButton.addEventListener('click', sendMessage);
    
    // Clear chat button
    clearChatBtn.addEventListener('click', clearChat);
}

// ==================== Clear Chat ====================
function clearChat() {
    chatHistory = [];
    chatMessages.innerHTML = `
        <div class="welcome-message">
            <h2>👋 Welcome to RAG Chatbot!</h2>
            <p>Upload PDF documents to build your knowledge base.</p>
            <p>Then ask questions about your documents.</p>
        </div>
    `;
}

// ==================== File Handling ====================
function handleFileSelect(e) {
    const file = e.target.files[0];
    if (file) {
        handleFile(file);
    }
}

async function handleFile(file) {
    // Validate file type
    if (!file.name.toLowerCase().endsWith('.pdf')) {
        showUploadStatus('Please upload a PDF file', 'error');
        return;
    }

    showUploadStatus('Processing PDF...', 'loading');

    // Create form data for file upload
    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch(`${API_BASE}/upload`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (response.ok) {
            showUploadStatus(`✓ ${data.filename} uploaded (${data.chunks_created} chunks)`, 'success');
            loadStats();
            loadDocuments();
        } else {
            showUploadStatus(data.detail || 'Upload failed', 'error');
        }
    } catch (error) {
        showUploadStatus('Error connecting to server', 'error');
        console.error('Upload error:', error);
    }

    // Reset file input
    fileInput.value = '';
}

function showUploadStatus(message, type) {
    uploadStatus.textContent = message;
    uploadStatus.className = 'upload-status ' + type;
    
    // Auto-hide success messages after 5 seconds
    if (type === 'success') {
        setTimeout(() => {
            uploadStatus.className = 'upload-status';
        }, 5000);
    }
}

// ==================== Stats Loading ====================
async function loadStats() {
    try {
        const response = await fetch(`${API_BASE}/stats`);
        const data = await response.json();
        
        chunkCount.textContent = data.total_vectors;
        headerStats.textContent = `${data.total_vectors} chunks in knowledge base`;
        
        // Estimate document count (rough estimate based on avg chunks per doc)
        const estimatedDocs = Math.ceil(data.total_vectors / 10) || 0;
        docCount.textContent = estimatedDocs;
    } catch (error) {
        console.error('Error loading stats:', error);
        headerStats.textContent = 'Unable to connect to server';
    }
}

// ==================== Document Management ====================
async function loadDocuments() {
    try {
        const response = await fetch(`${API_BASE}/documents`);
        const data = await response.json();
        
        if (data.documents && data.documents.length > 0) {
            docCount.textContent = data.documents.length;
            documentsContainer.innerHTML = data.documents.map(doc => `
                <div class="document-item" data-filename="${doc}">
                    <span class="doc-name" title="${doc}">📄 ${doc}</span>
                    <button class="delete-btn" onclick="deleteDocument('${doc}')">Delete</button>
                </div>
            `).join('');
        } else {
            docCount.textContent = '0';
            documentsContainer.innerHTML = '<p class="no-documents">No documents uploaded yet</p>';
        }
    } catch (error) {
        console.error('Error loading documents:', error);
        documentsContainer.innerHTML = '<p class="no-documents">Error loading documents</p>';
    }
}

async function deleteDocument(filename) {
    // Confirm before deleting
    if (!confirm(`Are you sure you want to delete "${filename}"?`)) {
        return;
    }

    // Find and disable the delete button
    const docItem = document.querySelector(`.document-item[data-filename="${filename}"]`);
    const deleteBtn = docItem?.querySelector('.delete-btn');
    if (deleteBtn) {
        deleteBtn.disabled = true;
        deleteBtn.textContent = 'Deleting...';
    }

    try {
        const response = await fetch(`${API_BASE}/documents/${encodeURIComponent(filename)}`, {
            method: 'DELETE'
        });

        const data = await response.json();

        if (response.ok) {
            showUploadStatus(`✓ Deleted ${filename} (${data.chunks_deleted} chunks)`, 'success');
            // Reload documents and stats
            loadDocuments();
            loadStats();
        } else {
            showUploadStatus(data.detail || 'Delete failed', 'error');
            if (deleteBtn) {
                deleteBtn.disabled = false;
                deleteBtn.textContent = 'Delete';
            }
        }
    } catch (error) {
        showUploadStatus('Error connecting to server', 'error');
        console.error('Delete error:', error);
        if (deleteBtn) {
            deleteBtn.disabled = false;
            deleteBtn.textContent = 'Delete';
        }
    }
}

// ==================== Chat Functions ====================
async function sendMessage() {
    const question = chatInput.value.trim();
    if (!question || isProcessing) return;

    isProcessing = true;
    sendButton.disabled = true;

    // Clear welcome message if present
    const welcome = chatMessages.querySelector('.welcome-message');
    if (welcome) welcome.remove();

    // Add user message to chat
    addMessage(question, 'user');
    chatInput.value = '';
    chatInput.style.height = 'auto';

    // Show typing indicator while waiting for response
    const typingId = addTypingIndicator();

    try {
        const response = await fetch(`${API_BASE}/chat`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                question: question,
                chat_history: chatHistory,
                use_reranker: true
            })
        });

        const data = await response.json();

        // Remove typing indicator
        removeTypingIndicator(typingId);

        if (response.ok) {
            // Add assistant response to chat
            addMessage(data.answer, 'assistant', data.sources);
            
            // Update chat history for context in future messages
            chatHistory.push({ role: 'user', content: question });
            chatHistory.push({ role: 'assistant', content: data.answer });
            
            // Keep only last 10 messages in history to avoid token limits
            if (chatHistory.length > 10) {
                chatHistory = chatHistory.slice(-10);
            }
        } else {
            addMessage(data.detail || 'Sorry, an error occurred.', 'assistant');
        }
    } catch (error) {
        removeTypingIndicator(typingId);
        addMessage('Sorry, I couldn\'t connect to the server. Please make sure the backend is running.', 'assistant');
        console.error('Chat error:', error);
    }

    isProcessing = false;
    sendButton.disabled = false;
}

function addMessage(content, role, sources = []) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${role}`;
    
    // Create avatar
    const avatar = document.createElement('div');
    avatar.className = 'message-avatar';
    avatar.textContent = role === 'user' ? '👤' : '🤖';
    
    // Create message content
    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';
    contentDiv.textContent = content;
    
    // Add sources if available
    if (sources && sources.length > 0) {
        const sourcesDiv = document.createElement('div');
        sourcesDiv.className = 'message-sources';
        sourcesDiv.innerHTML = '📎 Sources: ' + sources.map(s => `<span>${s}</span>`).join('');
        contentDiv.appendChild(sourcesDiv);
    }
    
    messageDiv.appendChild(avatar);
    messageDiv.appendChild(contentDiv);
    chatMessages.appendChild(messageDiv);
    
    // Scroll to bottom to show new message
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function addTypingIndicator() {
    const id = 'typing-' + Date.now();
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message assistant';
    messageDiv.id = id;
    
    const avatar = document.createElement('div');
    avatar.className = 'message-avatar';
    avatar.textContent = '🤖';
    
    const indicator = document.createElement('div');
    indicator.className = 'typing-indicator';
    indicator.innerHTML = '<span></span><span></span><span></span>';
    
    messageDiv.appendChild(avatar);
    messageDiv.appendChild(indicator);
    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    
    return id;
}

function removeTypingIndicator(id) {
    const element = document.getElementById(id);
    if (element) element.remove();
}
