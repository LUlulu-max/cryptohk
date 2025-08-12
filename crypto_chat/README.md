# Crypto Chat Frontend

A modern, responsive web interface for interacting with the Crypto Expert RAG API.

## Features

- **Modern Chat Interface**: Clean, intuitive design with real-time messaging
- **API Health Monitoring**: Visual status indicator showing connection state
- **Quick Questions**: Pre-defined cryptocurrency questions for easy testing
- **Settings Panel**: Configure API endpoint and conversation settings
- **Message History**: Automatic conversation saving (when backend supports it)
- **Source Citations**: Display sources used by the AI for responses
- **Responsive Design**: Works on desktop and mobile devices
- **Local Storage**: Remembers your settings between sessions

## Getting Started

### Prerequisites

- A web browser (Chrome, Firefox, Safari, Edge)
- The Crypto Expert API running (typically on `http://localhost:8001`)

### Running the Frontend

1. **Simple HTTP Server (Recommended)**:
   ```bash
   # Using Python (if installed)
   python -m http.server 8080
   # OR using Node.js (if installed)
   npx http-server -p 8080
   ```
   Then open: `http://localhost:8080`

2. **Direct File Access**:
   Simply open `index.html` in your web browser by double-clicking it.

### Configuration

1. Click the settings gear icon (⚙️) in the bottom-right corner
2. Update the **API Base URL** if your backend is running on a different port
3. Optionally set a custom **Conversation ID** to maintain chat history

## Usage

### Basic Chat
1. Type your question in the input field
2. Press Enter or click the send button
3. Wait for the AI response

### Quick Questions
Click any of the predefined question buttons:
- "What is Bitcoin?"
- "How does DeFi work?"
- "Smart Contracts"
- "Blockchain Basics"

### Features

- **Status Indicator**: 
  - 🔴 Red: Disconnected from API
  - 🟡 Yellow: Connecting to API
  - 🟢 Green: Connected and ready

- **Source Citations**: When the AI provides sources, click "Sources" to see what documents were referenced

- **Clear Chat**: Use the settings panel to clear your conversation history

## API Integration

The frontend communicates with these API endpoints:

- `GET /api/v1/health` - Check API status
- `POST /api/v1/chat` - Send chat messages
- `POST /api/v1/conversations/save` - Save conversation history (optional)

### Expected API Request Format

```json
{
  "message": "What is Bitcoin?",
  "user_id": "default_user",
  "context": {
    "conversation_id": "chat-1642534567890-abc123def",
    "include_sources": true
  }
}
```

### Expected API Response Format

```json
{
  "response": "Bitcoin is a decentralized digital currency...",
  "sources": ["source1", "source2"],
  "confidence": 0.95,
  "timestamp": "2025-07-16T04:30:00Z",
  "user_id": "default_user"
}
```

## Customization

### Styling
Edit `styles.css` to customize:
- Color scheme
- Typography
- Layout dimensions
- Animation effects

### Functionality
Edit `script.js` to customize:
- API endpoints
- Message formatting
- Error handling
- Additional features

## Browser Compatibility

- ✅ Chrome 70+
- ✅ Firefox 65+
- ✅ Safari 12+
- ✅ Edge 79+

## Troubleshooting

### "Disconnected" Status
- Ensure the backend API is running on the configured URL
- Check for CORS issues if running on different domains
- Verify the API health endpoint is accessible

### Messages Not Sending
- Check browser console for error messages
- Verify API endpoint URLs in settings
- Ensure the backend `/api/v1/chat` endpoint is working

### Styling Issues
- Clear browser cache and refresh
- Check browser developer tools for CSS errors
- Ensure all CSS files are loading properly

## Development

### File Structure
```
crypto_chat/
├── index.html          # Main HTML structure
├── styles.css          # CSS styling
├── script.js           # JavaScript functionality
└── README.md          # This file
```

### Adding Features
1. Add HTML elements in `index.html`
2. Style them in `styles.css`
3. Add functionality in `script.js`
4. Test with the backend API

## License

This frontend is part of the Crypto Expert project and follows the same licensing terms.
