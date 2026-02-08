// Chat Interface JavaScript - SSE Event Handling

let currentEventSource = null;
let currentMessageId = 0;

// Main function to send message
function sendMessage() {
    console.log('sendMessage called');
    const input = document.getElementById('queryInput');
    const query = input.value.trim();
    
    console.log('Query:', query);
    
    if (!query) {
        console.log('Empty query, returning');
        return;
    }
    
    // Disable input while processing
    setInputState(false);
    
    // Add user message
    addUserMessage(query);
    input.value = '';
    
    // Create assistant message container
    const messageId = ++currentMessageId;
    const assistantMsg = addAssistantMessage(messageId);
    
    // Start SSE stream (thinking blocks are per-message now)
    startChatStream(query, messageId, assistantMsg);
}

// Set input enabled/disabled state
function setInputState(enabled) {
    const input = document.getElementById('queryInput');
    const sendBtn = document.getElementById('sendBtn');
    const sendIcon = document.getElementById('sendIcon');
    const loadingIcon = document.getElementById('loadingIcon');
    
    input.disabled = !enabled;
    sendBtn.disabled = !enabled;
    
    if (enabled) {
        sendIcon.style.display = 'inline';
        loadingIcon.style.display = 'none';
        input.focus();
    } else {
        sendIcon.style.display = 'none';
        loadingIcon.style.display = 'inline';
    }
}

// Add user message to chat
function addUserMessage(text) {
    const messagesArea = document.getElementById('messages');
    
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message user';
    messageDiv.innerHTML = `
        <div class="message-avatar">👤</div>
        <div class="message-bubble">
            <div class="message-content">
                <p>${escapeHtml(text)}</p>
            </div>
        </div>
    `;
    
    messagesArea.appendChild(messageDiv);
    scrollToBottom();
}

// Add assistant message container
function addAssistantMessage(messageId) {
    const messagesArea = document.getElementById('messages');
    
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message assistant';
    messageDiv.id = `msg-${messageId}`;
    messageDiv.innerHTML = `
        <div class="message-avatar">🤖</div>
        <div class="message-bubble">
            <div class="thinking-blocks" id="thinking-${messageId}"></div>
            <div class="message-content" id="answer-${messageId}" style="display:none;">
                <div class="answer-text" id="answer-text-${messageId}"></div>
            </div>
        </div>
    `;
    
    messagesArea.appendChild(messageDiv);
    scrollToBottom();
    
    return messageDiv;
}

// Start SSE chat stream
function startChatStream(query, messageId, assistantMsg) {
    // Close previous stream if exists
    if (currentEventSource) {
        currentEventSource.close();
    }
    
    const url = `/chat-stream?q=${encodeURIComponent(query)}`;
    const eventSource = new EventSource(url);
    currentEventSource = eventSource;
    
    const thinkingContainer = document.getElementById(`thinking-${messageId}`);
    const answerContainer = document.getElementById(`answer-${messageId}`);
    const answerText = document.getElementById(`answer-text-${messageId}`);
    
    let hasAnswer = false;
    
    // Route event - show which backend is being used
    eventSource.addEventListener('route', (e) => {
        const data = JSON.parse(e.data);
        const indicator = document.getElementById('routeIndicator');
        
        if (data.backend === 'qdrant') {
            indicator.textContent = '🔍 Qdrant RAG';
            indicator.className = 'route-indicator qdrant';
        } else if (data.backend === 'cognee') {
            indicator.textContent = '🕸️ cognee Graph';
            indicator.className = 'route-indicator cognee';
        }
    });
    
    // Thinking events - update progress blocks
    eventSource.addEventListener('thinking', (e) => {
        const data = JSON.parse(e.data);
        updateThinkingBlock(thinkingContainer, data);
    });
    
    // Chunks event - show retrieved documents
    eventSource.addEventListener('chunks', (e) => {
        const data = JSON.parse(e.data);
        showChunksPreview(thinkingContainer, data.data);
    });
    
    // Token event - stream answer text
    let accumulatedText = '';
    eventSource.addEventListener('token', (e) => {
        const data = JSON.parse(e.data);
        
        if (!hasAnswer) {
            answerContainer.style.display = 'block';
            hasAnswer = true;
        }
        
        // Accumulate text for markdown rendering
        accumulatedText += data.text;
        
        // Render as markdown if marked is available, otherwise plain text
        if (typeof marked !== 'undefined') {
            answerText.innerHTML = marked.parse(accumulatedText);
        } else {
            answerText.textContent = accumulatedText;
        }
        scrollToBottom();
    });
    
    // Done event - finalize message
    eventSource.addEventListener('done', (e) => {
        eventSource.close();
        currentEventSource = null;
        
        // Mark answer as complete (removes cursor)
        if (answerText) {
            answerText.classList.add('complete');
        }
        
        // Re-enable input
        setInputState(true);
        
        // Clear route indicator
        setTimeout(() => {
            const indicator = document.getElementById('routeIndicator');
            indicator.textContent = '';
            indicator.className = 'route-indicator';
        }, 2000);
    });
    
    // Error event
    eventSource.addEventListener('error', (e) => {
        console.error('SSE error:', e);
        eventSource.close();
        currentEventSource = null;
        
        if (!hasAnswer) {
            answerContainer.style.display = 'block';
            answerText.textContent = '❌ Connection error. Please try again.';
            answerText.classList.add('complete');
        }
        
        setInputState(true);
    });
    
    // Add timeout (90 seconds - cognee queries can be slow)
    setTimeout(() => {
        if (currentEventSource === eventSource) {
            console.warn('Request timeout after 90s');
            eventSource.close();
            currentEventSource = null;
            
            if (!hasAnswer) {
                answerContainer.style.display = 'block';
                answerText.textContent = '⏱️ Request timed out. Try a more specific question or use simple factual queries instead of complex analysis.';
                answerText.classList.add('complete');
            }
            
            setInputState(true);
        }
    }, 90000);
}

// Update thinking block with progress
function updateThinkingBlock(container, data) {
    // Use container's parent message ID to scope thinking blocks per message
    const messageId = container.id.split('-')[1];
    const blockId = `thinking-block-${messageId}-${data.step}`;
    let block = document.getElementById(blockId);
    
    if (!block) {
        block = createThinkingBlock(data.step, blockId);
        container.appendChild(block);
    }
    
    const header = block.querySelector('.thinking-header');
    const title = block.querySelector('.thinking-title');
    const status = block.querySelector('.thinking-status');
    
    // Update title with message if available
    if (data.message) {
        title.innerHTML = `<span>${getStepIcon(data.step)}</span> ${data.message}`;
    } else {
        title.innerHTML = `<span>${getStepIcon(data.step)}</span> ${getStepName(data.step)}`;
    }
    
    // Update status
    if (data.status === 'running') {
        block.className = 'thinking-block running';
        status.innerHTML = '<span>🔄</span> Running...';
    } else if (data.status === 'complete') {
        block.className = 'thinking-block complete';
        const timeStr = data.time_ms ? `${data.time_ms.toFixed(1)}ms` : 'done';
        status.innerHTML = `<span>✓</span> ${timeStr}`;
        
        // Add extra info to content if available
        const content = block.querySelector('.thinking-content');
        
        if (data.step === 'routing' && data.backend) {
            const backendLabel = data.backend === 'qdrant' ? 'Qdrant RAG' : 'cognee Graph';
            const categoryLabel = data.category ? data.category.replace('_', ' ') : 'unknown';
            content.innerHTML = `
                <div class="routing-details">
                    <div><strong>Backend:</strong> <span class="badge ${data.backend}">${backendLabel}</span></div>
                    <div><strong>Category:</strong> ${categoryLabel}</div>
                    <div><strong>Reason:</strong> ${data.reasoning || 'N/A'}</div>
                </div>
            `;
        } else if (data.step === 'embedding' && data.vector_preview) {
            content.innerHTML = `
                <div class="vector-preview">
                    <strong>Query Vector:</strong>
                    <code>${escapeHtml(data.vector_preview)}</code>
                </div>
            `;
        } else if (data.chunks_found || data.results_found) {
            const count = data.chunks_found || data.results_found;
            content.innerHTML = `Found ${count} ${data.chunks_found ? 'chunks' : 'results'}`;
        }
    }
    
    scrollToBottom();
}

// Create a new thinking block
function createThinkingBlock(step, blockId) {
    const block = document.createElement('div');
    block.className = 'thinking-block';
    block.id = blockId;
    block.innerHTML = `
        <div class="thinking-header" onclick="toggleThinkingContent('${blockId}')">
            <div class="thinking-title">
                <span>${getStepIcon(step)}</span> ${getStepName(step)}
            </div>
            <div class="thinking-status">
                <span>⏳</span> Starting...
            </div>
        </div>
        <div class="thinking-content" id="${blockId}-content"></div>
    `;
    return block;
}

// Toggle thinking block content visibility
function toggleThinkingContent(blockId) {
    const content = document.getElementById(`${blockId}-content`);
    if (content) {
        content.classList.toggle('expanded');
    }
}

// Show chunks preview in thinking block
function showChunksPreview(container, chunks) {
    const messageId = container.id.split('-')[1];
    // Try both retrieval and graph_search blocks
    let blockId = `thinking-block-${messageId}-retrieval`;
    let block = document.getElementById(blockId);
    
    if (!block) {
        blockId = `thinking-block-${messageId}-graph_search`;
        block = document.getElementById(blockId);
    }
    
    if (!block) return;
    
    const content = block.querySelector('.thinking-content');
    
    const chunksHtml = chunks.map((chunk, idx) => `
        <div class="chunk-item">
            <div class="chunk-header">
                <span>Chunk ${idx + 1} • ${chunk.type || 'unknown'}</span>
                <span class="chunk-score">Score: ${chunk.score}</span>
            </div>
            <div class="chunk-text">${escapeHtml(chunk.text)}</div>
            ${chunk.vector_preview ? `<div class="chunk-vector"><strong>Vector:</strong> <code>${escapeHtml(chunk.vector_preview)}</code></div>` : ''}
        </div>
    `).join('');
    
    content.innerHTML = `
        <div class="chunks-preview">
            ${chunksHtml}
        </div>
    `;
}

// Get step icon
function getStepIcon(step) {
    const icons = {
        'routing': '🎯',
        'embedding': '🔤',
        'retrieval': '🔍',
        'generation': '✨',
        'graph_search': '🕸️',
        'formatting': '📝',
    };
    return icons[step] || '⚙️';
}

// Get step display name
function getStepName(step) {
    const names = {
        'routing': 'Query Routing',
        'embedding': 'Embedding Query',
        'retrieval': 'Retrieving Documents',
        'generation': 'Generating Answer',
        'graph_search': 'Searching Knowledge Graph',
        'formatting': 'Formatting Results',
    };
    return names[step] || step;
}

// Scroll to bottom of messages
function scrollToBottom() {
    const messagesArea = document.getElementById('messages');
    messagesArea.scrollTop = messagesArea.scrollHeight;
}

// Escape HTML for safe display
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Set query from example button and send
function setQuery(text) {
    const input = document.getElementById('queryInput');
    input.value = text;
    input.focus();
    sendMessage();
}

// Stop generation
function stopGeneration() {
    if (currentEventSource) {
        currentEventSource.close();
        currentEventSource = null;
    }
    setInputState(true);
}

// Onboarding functions
function showOnboarding() {
    const tooltip = document.getElementById('onboarding-tooltip');
    tooltip.classList.remove('hidden');
}

function closeOnboarding() {
    const tooltip = document.getElementById('onboarding-tooltip');
    tooltip.classList.add('hidden');
    localStorage.setItem('onboarding-seen', 'true');
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
    const input = document.getElementById('queryInput');
    input.focus();
    
    // Show onboarding on first visit
    const hasSeenOnboarding = localStorage.getItem('onboarding-seen');
    if (!hasSeenOnboarding) {
        setTimeout(() => showOnboarding(), 1000);
    }
});
