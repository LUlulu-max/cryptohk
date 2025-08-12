class CryptoChatApp {
    constructor() {
        this.apiBaseUrl = 'http://localhost:8001';
        this.conversationId = this.generateConversationId();
        this.isConnected = false;
        this.messageHistory = [];
        
        this.initializeElements();
        this.bindEvents();
        this.checkAPIConnection();
        this.loadSettings();
    }

    initializeElements() {
        this.chatMessages = document.getElementById('chatMessages');
        this.messageInput = document.getElementById('messageInput');
        this.sendButton = document.getElementById('sendButton');
        this.loadingOverlay = document.getElementById('loadingOverlay');
        this.statusDot = document.getElementById('status-dot');
        this.statusText = document.getElementById('status-text');
        this.settingsPanel = document.getElementById('settingsPanel');
        this.settingsButton = document.getElementById('settingsButton');
        this.apiUrlInput = document.getElementById('apiUrl');
        this.conversationIdInput = document.getElementById('conversationId');
    }

    bindEvents() {
        // Send message events
        this.sendButton.addEventListener('click', () => this.sendMessage());
        this.messageInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                this.sendMessage();
            }
        });

        // Quick question buttons
        document.querySelectorAll('.quick-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                const question = btn.getAttribute('data-question');
                this.messageInput.value = question;
                this.sendMessage();
            });
        });

        // Settings panel
        this.settingsButton.addEventListener('click', () => {
            this.settingsPanel.classList.add('open');
        });

        document.getElementById('closeSettings').addEventListener('click', () => {
            this.settingsPanel.classList.remove('open');
        });

        // Clear chat
        document.getElementById('clearChat').addEventListener('click', () => {
            this.clearChat();
        });

        // Save settings on change
        this.apiUrlInput.addEventListener('change', () => {
            this.apiBaseUrl = this.apiUrlInput.value;
            this.saveSettings();
            this.checkAPIConnection();
        });

        this.conversationIdInput.addEventListener('change', () => {
            this.conversationId = this.conversationIdInput.value || this.generateConversationId();
            this.saveSettings();
        });
    }

    generateConversationId() {
        return `chat-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;
    }

    async checkAPIConnection() {
        try {
            this.updateStatus('connecting', 'Connecting...');
            
            const response = await fetch(`${this.apiBaseUrl}/api/v1/health`, {
                method: 'GET',
                headers: {
                    'Content-Type': 'application/json',
                },
            });

            if (response.ok) {
                const data = await response.json();
                this.isConnected = true;
                this.updateStatus('connected', 'Connected');
                console.log('API Health:', data);
            } else {
                throw new Error(`HTTP ${response.status}`);
            }
        } catch (error) {
            console.error('API connection failed:', error);
            this.isConnected = false;
            this.updateStatus('disconnected', 'Disconnected');
        }
    }

    updateStatus(status, text) {
        this.statusDot.className = `status-dot ${status}`;
        this.statusText.textContent = text;
    }

    async sendMessage() {
        const message = this.messageInput.value.trim();
        if (!message) return;

        if (!this.isConnected) {
            this.showError('Not connected to the API. Please check your settings.');
            return;
        }

        // Clear input and disable send button
        this.messageInput.value = '';
        this.sendButton.disabled = true;

        // Add user message to chat
        this.addMessage(message, 'user');

        // Show loading
        this.showLoading(true);

        try {
            const response = await fetch(`${this.apiBaseUrl}/api/v1/chat`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    message: message,
                    user_id: "default_user",
                    context: {
                        conversation_id: this.conversationId,
                        include_sources: true
                    }
                })
            });

            if (!response.ok) {
                throw new Error(`HTTP ${response.status}: ${response.statusText}`);
            }

            const data = await response.json();
            
            // Add bot response to chat (supports optional image)
            this.addMessage(data.response, 'bot', data.sources, data.image_url || null);
            
            // Store message history with reformulated query if available
            this.messageHistory.push({
                user: message,
                bot: data.response,
                timestamp: new Date().toISOString(),
                sources: data.sources,
                reformulated_query: data.reformulated_query || null,
                image_url: data.image_url || null
            });

            // Show reformulated query in console for debugging
            if (data.reformulated_query && data.reformulated_query !== message) {
                console.log('🔄 Query Reformulation:');
                console.log('  Original:', message);
                console.log('  Reformulated:', data.reformulated_query);
            }

            // Try to save conversation (optional)
            this.saveConversation();

        } catch (error) {
            console.error('Error sending message:', error);
            this.showError(`Failed to send message: ${error.message}`);
        } finally {
            this.showLoading(false);
            this.sendButton.disabled = false;
            this.messageInput.focus();
        }
    }

    addMessage(text, sender, sources = null, imageUrl = null) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${sender}-message`;

        const avatar = document.createElement('div');
        avatar.className = 'message-avatar';
        avatar.innerHTML = sender === 'user' ? '<i class="fas fa-user"></i>' : '<i class="fas fa-robot"></i>';

        const content = document.createElement('div');
        content.className = 'message-content';

        const messageText = document.createElement('div');
        messageText.className = 'message-text';
        messageText.textContent = text;

        const messageTime = document.createElement('div');
        messageTime.className = 'message-time';
        messageTime.textContent = new Date().toLocaleTimeString();

        content.appendChild(messageText);
        
        // Optional image rendering
        if (imageUrl) {
            // Prefix relative URLs with API base
            const resolvedUrl = imageUrl.startsWith('/') ? `${this.apiBaseUrl}${imageUrl}` : imageUrl;
            const img = document.createElement('img');
            img.src = resolvedUrl;
            img.alt = 'attachment';
            img.className = 'chat-image';
            img.addEventListener('click', () => window.open(resolvedUrl, '_blank'));
            content.appendChild(img);
        }

        content.appendChild(messageTime);

        // Add sources if available
        if (sources && sources.length > 0) {
            const sourcesDiv = document.createElement('div');
            sourcesDiv.className = 'message-sources';
            sourcesDiv.innerHTML = `
                <details>
                    <summary>Sources (${sources.length})</summary>
                    <ul>
                        ${sources.map(source => `<li>${source.content ? source.content.substring(0, 100) + '...' : 'Source document'}</li>`).join('')}
                    </ul>
                </details>
            `;
            content.appendChild(sourcesDiv);
        }

        messageDiv.appendChild(avatar);
        messageDiv.appendChild(content);

        this.chatMessages.appendChild(messageDiv);
        this.scrollToBottom();
    }

    showError(message) {
        const errorDiv = document.createElement('div');
        errorDiv.className = 'message bot-message';
        errorDiv.innerHTML = `
            <div class="message-avatar">
                <i class="fas fa-exclamation-triangle"></i>
            </div>
            <div class="message-content">
                <div class="message-text error-message">
                    ${message}
                </div>
                <div class="message-time">${new Date().toLocaleTimeString()}</div>
            </div>
        `;
        this.chatMessages.appendChild(errorDiv);
        this.scrollToBottom();
    }

    showLoading(show) {
        if (show) {
            this.loadingOverlay.classList.add('show');
        } else {
            this.loadingOverlay.classList.remove('show');
        }
    }

    scrollToBottom() {
        this.chatMessages.scrollTop = this.chatMessages.scrollHeight;
    }

    clearChat() {
        // Keep only the welcome message
        const welcomeMessage = this.chatMessages.querySelector('.message');
        this.chatMessages.innerHTML = '';
        if (welcomeMessage) {
            this.chatMessages.appendChild(welcomeMessage);
        }
        this.messageHistory = [];
        this.conversationId = this.generateConversationId();
        this.conversationIdInput.value = this.conversationId;
        this.saveSettings();
    }

    async saveConversation() {
        if (this.messageHistory.length === 0) return;

        try {
            const messages = this.messageHistory.flatMap(item => [
                { 
                    role: 'user', 
                    content: item.user, 
                    timestamp: item.timestamp,
                    reformulated_content: item.reformulated_query || null
                },
                { 
                    role: 'assistant', 
                    content: item.bot, 
                    timestamp: item.timestamp,
                    reformulated_content: null  // Only user messages have reformulated content
                }
            ]);

            await fetch(`${this.apiBaseUrl}/api/v1/conversations/save`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    conversation_id: this.conversationId,
                    messages: messages
                })
            });
        } catch (error) {
            console.warn('Failed to save conversation:', error);
            // Don't show error to user as this is optional
        }
    }

    saveSettings() {
        const settings = {
            apiBaseUrl: this.apiBaseUrl,
            conversationId: this.conversationId
        };
        localStorage.setItem('cryptoChatSettings', JSON.stringify(settings));
    }

    loadSettings() {
        try {
            const saved = localStorage.getItem('cryptoChatSettings');
            if (saved) {
                const settings = JSON.parse(saved);
                this.apiBaseUrl = settings.apiBaseUrl || this.apiBaseUrl;
                this.conversationId = settings.conversationId || this.conversationId;
                
                this.apiUrlInput.value = this.apiBaseUrl;
                this.conversationIdInput.value = this.conversationId;
            }
        } catch (error) {
            console.warn('Failed to load settings:', error);
        }
    }
}

// Custom styles for sources
const sourcesStyle = document.createElement('style');
sourcesStyle.textContent = `
    .message-sources {
        margin-top: 8px;
        font-size: 0.8rem;
    }
    
    .message-sources details {
        cursor: pointer;
    }
    
    .message-sources summary {
        color: #666;
        font-weight: 500;
    }
    
    .message-sources ul {
        margin-top: 5px;
        padding-left: 20px;
    }
    
    .message-sources li {
        margin-bottom: 3px;
        color: #888;
    }
`;
document.head.appendChild(sourcesStyle);

// Initialize the app when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    new CryptoChatApp();
});
