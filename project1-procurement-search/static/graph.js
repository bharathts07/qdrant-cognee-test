// Knowledge Graph Visualization using D3.js Force-Directed Graph

let graphData = null;
let simulation = null;
let currentFilter = 'all';
let selectedNode = null;

// SVG dimensions - responsive
function getGraphDimensions() {
    return {
        width: window.innerWidth,
        height: window.innerHeight - (window.innerWidth <= 768 ? 180 : 140)
    };
}

let { width, height } = getGraphDimensions();

// Create SVG
const svg = d3.select('#graph');
const g = svg.append('g');

// Add zoom behavior
const zoom = d3.zoom()
    .scaleExtent([0.1, 4])
    .on('zoom', (event) => {
        g.attr('transform', event.transform);
    });

svg.call(zoom);

// Tooltip
const tooltip = d3.select('#tooltip');

// Load graph data
async function loadGraph() {
    try {
        const response = await fetch('/api/graph-data');
        graphData = await response.json();
        
        // Update stats
        document.getElementById('vendor-count').textContent = graphData.stats.vendors;
        document.getElementById('product-count').textContent = graphData.stats.products;
        document.getElementById('relationship-count').textContent = graphData.stats.relationships;
        
        // Remove loading indicator
        document.getElementById('loading').style.display = 'none';
        
        // Draw graph
        drawGraph();
    } catch (error) {
        console.error('Error loading graph:', error);
        document.getElementById('loading').innerHTML = '<div style="color: #e53e3e;">Error loading graph data</div>';
    }
}

// Draw the force-directed graph
function drawGraph() {
    // Clear existing graph
    g.selectAll('*').remove();
    
    // Get filtered data
    const filteredData = getFilteredData();
    
    // Create force simulation
    simulation = d3.forceSimulation(filteredData.nodes)
        .force('link', d3.forceLink(filteredData.edges)
            .id(d => d.id)
            .distance(d => 150 - (d.weight * 5)) // Closer for stronger relationships
            .strength(0.5))
        .force('charge', d3.forceManyBody()
            .strength(-400))
        .force('center', d3.forceCenter(width / 2, height / 2))
        .force('collision', d3.forceCollide().radius(d => d.size + 10));
    
    // Create links
    const link = g.append('g')
        .selectAll('line')
        .data(filteredData.edges)
        .join('line')
        .attr('class', 'link')
        .attr('stroke-width', d => Math.sqrt(d.weight) + 1);
    
    // Create nodes
    const node = g.append('g')
        .selectAll('g')
        .data(filteredData.nodes)
        .join('g')
        .attr('class', d => `node ${d.type}`)
        .call(drag(simulation));
    
    // Add circles to nodes
    node.append('circle')
        .attr('r', d => d.size || 10)
        .on('mouseover', handleMouseOver)
        .on('mouseout', handleMouseOut)
        .on('click', handleClick);
    
    // Add labels to nodes
    node.append('text')
        .text(d => d.label)
        .attr('x', 0)
        .attr('y', d => (d.size || 10) + 15)
        .attr('text-anchor', 'middle');
    
    // Update positions on each tick
    simulation.on('tick', () => {
        link
            .attr('x1', d => d.source.x)
            .attr('y1', d => d.source.y)
            .attr('x2', d => d.target.x)
            .attr('y2', d => d.target.y);
        
        node.attr('transform', d => `translate(${d.x},${d.y})`);
    });
}

// Get filtered data based on current filter
function getFilteredData() {
    if (currentFilter === 'all') {
        return {
            nodes: graphData.nodes,
            edges: graphData.edges
        };
    }
    
    // Filter nodes
    const filteredNodes = graphData.nodes.filter(n => n.type === currentFilter);
    const nodeIds = new Set(filteredNodes.map(n => n.id));
    
    // Filter edges to only include those connecting filtered nodes
    const filteredEdges = graphData.edges.filter(e => 
        nodeIds.has(e.source.id || e.source) && nodeIds.has(e.target.id || e.target)
    );
    
    return {
        nodes: filteredNodes,
        edges: filteredEdges
    };
}

// Drag behavior
function drag(simulation) {
    function dragstarted(event) {
        if (!event.active) simulation.alphaTarget(0.3).restart();
        event.subject.fx = event.subject.x;
        event.subject.fy = event.subject.y;
    }
    
    function dragged(event) {
        event.subject.fx = event.event.x;
        event.subject.fy = event.event.y;
    }
    
    function dragended(event) {
        if (!event.active) simulation.alphaTarget(0);
        event.subject.fx = null;
        event.subject.fy = null;
    }
    
    return d3.drag()
        .on('start', dragstarted)
        .on('drag', dragged)
        .on('end', dragended);
}

// Mouse over handler
function handleMouseOver(event, d) {
    // Show tooltip
    const typeLabel = d.type === 'vendor' ? 'Vendor (Supplier)' : 
                      d.type === 'brand' ? 'Brand (Manufacturer)' : 
                      'Product Category';
    
    const tooltipContent = `
        <div class="tooltip-title">${d.label}</div>
        <div class="tooltip-info">
            <div>Type: ${typeLabel}</div>
            <div>Occurrences: ${d.count || 0}</div>
            <div>Click to highlight connections</div>
        </div>
    `;
    
    tooltip
        .html(tooltipContent)
        .classed('visible', true)
        .style('left', (event.pageX + 15) + 'px')
        .style('top', (event.pageY - 10) + 'px');
}

// Mouse out handler
function handleMouseOut() {
    if (!selectedNode) {
        tooltip.classed('visible', false);
    }
}

// Click handler - highlight connected nodes and show details panel
function handleClick(event, d) {
    event.stopPropagation();
    
    if (selectedNode === d.id) {
        // Deselect
        selectedNode = null;
        resetHighlight();
        closePanel();
    } else {
        // Select and highlight
        selectedNode = d.id;
        highlightConnections(d);
        showDetailsPanel(d);
    }
}

// Highlight connections for a node
function highlightConnections(node) {
    // Get connected node IDs
    const connectedIds = new Set();
    connectedIds.add(node.id);
    
    graphData.edges.forEach(edge => {
        if (edge.source.id === node.id || edge.source === node.id) {
            connectedIds.add(edge.target.id || edge.target);
        }
        if (edge.target.id === node.id || edge.target === node.id) {
            connectedIds.add(edge.source.id || edge.source);
        }
    });
    
    // Dim non-connected nodes
    d3.selectAll('.node')
        .classed('dimmed', d => !connectedIds.has(d.id));
    
    // Highlight connected edges
    d3.selectAll('.link')
        .classed('highlighted', d => {
            const sourceId = d.source.id || d.source;
            const targetId = d.target.id || d.target;
            return (sourceId === node.id || targetId === node.id);
        })
        .classed('dimmed', d => {
            const sourceId = d.source.id || d.source;
            const targetId = d.target.id || d.target;
            return !(sourceId === node.id || targetId === node.id);
        });
}

// Reset highlighting
function resetHighlight() {
    d3.selectAll('.node').classed('dimmed', false);
    d3.selectAll('.link')
        .classed('highlighted', false)
        .classed('dimmed', false);
}

// Click background to deselect
svg.on('click', () => {
    selectedNode = null;
    resetHighlight();
    tooltip.classed('visible', false);
    closePanel();
});

// Show detailed information panel
function showDetailsPanel(node) {
    const panel = document.getElementById('side-panel');
    const title = document.getElementById('panel-title');
    const content = document.getElementById('panel-content');
    
    // Get connected nodes
    const connections = [];
    graphData.edges.forEach(edge => {
        if (edge.source.id === node.id || edge.source === node.id) {
            const targetId = edge.target.id || edge.target;
            const targetNode = graphData.nodes.find(n => n.id === targetId);
            if (targetNode) {
                connections.push({
                    node: targetNode,
                    weight: edge.weight,
                    label: edge.label
                });
            }
        }
        if (edge.target.id === node.id || edge.target === node.id) {
            const sourceId = edge.source.id || edge.source;
            const sourceNode = graphData.nodes.find(n => n.id === sourceId);
            if (sourceNode) {
                connections.push({
                    node: sourceNode,
                    weight: edge.weight,
                    label: edge.label
                });
            }
        }
    });
    
    // Sort by weight (most transactions first)
    connections.sort((a, b) => b.weight - a.weight);
    
    // Build panel content
    const typeLabel = node.type === 'vendor' ? 'Vendor' : 
                      node.type === 'brand' ? 'Brand' : 
                      'Product Category';
    
    const typeIcon = node.type === 'vendor' ? '🏢' : 
                     node.type === 'brand' ? '🏭' : 
                     '📦';
    
    title.innerHTML = `${typeIcon} ${node.label}`;
    
    let connectionsHTML = '';
    if (connections.length > 0) {
        const groupedConnections = {
            vendors: connections.filter(c => c.node.type === 'vendor'),
            brands: connections.filter(c => c.node.type === 'brand'),
            products: connections.filter(c => c.node.type === 'product')
        };
        
        // Show products if this is a vendor/brand
        if (node.type === 'vendor' || node.type === 'brand') {
            if (groupedConnections.products.length > 0) {
                connectionsHTML += `
                    <div class="panel-section">
                        <div class="panel-section-title">📦 Products Supplied (${groupedConnections.products.length})</div>
                        <ul class="connection-list">
                            ${groupedConnections.products.map(conn => `
                                <li class="connection-item product">
                                    <span class="connection-name">${conn.node.label}</span>
                                    <span class="connection-badge">${conn.weight} txn${conn.weight > 1 ? 's' : ''}</span>
                                </li>
                            `).join('')}
                        </ul>
                    </div>
                `;
            }
        }
        
        // Show vendors if this is a product
        if (node.type === 'product') {
            if (groupedConnections.vendors.length > 0) {
                connectionsHTML += `
                    <div class="panel-section">
                        <div class="panel-section-title">🏢 Supplied by Vendors (${groupedConnections.vendors.length})</div>
                        <ul class="connection-list">
                            ${groupedConnections.vendors.map(conn => `
                                <li class="connection-item vendor">
                                    <span class="connection-name">${conn.node.label}</span>
                                    <span class="connection-badge">${conn.weight} txn${conn.weight > 1 ? 's' : ''}</span>
                                </li>
                            `).join('')}
                        </ul>
                    </div>
                `;
            }
            
            if (groupedConnections.brands.length > 0) {
                connectionsHTML += `
                    <div class="panel-section">
                        <div class="panel-section-title">🏭 Popular Brands (${groupedConnections.brands.length})</div>
                        <ul class="connection-list">
                            ${groupedConnections.brands.map(conn => `
                                <li class="connection-item brand">
                                    <span class="connection-name">${conn.node.label}</span>
                                    <span class="connection-badge">${conn.weight} items</span>
                                </li>
                            `).join('')}
                        </ul>
                    </div>
                `;
            }
        }
    }
    
    // Generate insights
    let insights = '';
    const totalWeight = connections.reduce((sum, c) => sum + c.weight, 0);
    
    if (node.type === 'vendor') {
        const topProduct = connections.length > 0 ? connections[0] : null;
        insights = `
            <div class="panel-section">
                <div class="panel-section-title">💡 Insights</div>
                <div class="insight-box">
                    <strong>Total Transactions:</strong> ${node.count || 0}<br>
                    <strong>Product Variety:</strong> ${connections.length} different product${connections.length !== 1 ? 's' : ''}<br>
                    ${topProduct ? `<strong>Top Product:</strong> ${topProduct.node.label} (${topProduct.weight} transactions)` : ''}
                </div>
            </div>
        `;
    } else if (node.type === 'product') {
        const topVendor = connections.filter(c => c.node.type === 'vendor')[0];
        insights = `
            <div class="panel-section">
                <div class="panel-section-title">💡 Insights</div>
                <div class="insight-box">
                    <strong>Total Mentions:</strong> ${node.count || 0}<br>
                    <strong>Vendor Options:</strong> ${connections.filter(c => c.node.type === 'vendor').length} vendors supply this<br>
                    ${topVendor ? `<strong>Top Supplier:</strong> ${topVendor.node.label} (${topVendor.weight} transactions)` : ''}
                </div>
            </div>
        `;
    } else if (node.type === 'brand') {
        insights = `
            <div class="panel-section">
                <div class="panel-section-title">💡 Insights</div>
                <div class="insight-box">
                    <strong>Product Types:</strong> ${connections.length} different categories<br>
                    <strong>Total Items:</strong> ${totalWeight}
                </div>
            </div>
        `;
    }
    
    content.innerHTML = `
        <div class="panel-section">
            <div class="panel-section-title">ℹ️ Overview</div>
            <div class="info-grid">
                <div class="info-label">Type:</div>
                <div class="info-value">${typeLabel}</div>
                <div class="info-label">Occurrences:</div>
                <div class="info-value">${node.count || 0}</div>
                <div class="info-label">Connections:</div>
                <div class="info-value">${connections.length}</div>
            </div>
        </div>
        
        ${insights}
        ${connectionsHTML}
        
        ${connections.length === 0 ? '<div class="empty-state">No connections found</div>' : ''}
    `;
    
    panel.classList.add('open');
}

// Close details panel
function closePanel() {
    const panel = document.getElementById('side-panel');
    panel.classList.remove('open');
}

// Click background to deselect (moved to after closePanel definition)
svg.on('click', () => {
    selectedNode = null;
    resetHighlight();
    tooltip.classed('visible', false);
    closePanel();
});

// Filter buttons
document.querySelectorAll('.filter-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
        // Update active state
        document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
        e.target.classList.add('active');
        
        // Update filter and redraw
        currentFilter = e.target.dataset.filter;
        selectedNode = null;
        drawGraph();
    });
});

// Handle window resize
window.addEventListener('resize', () => {
    const dims = getGraphDimensions();
    width = dims.width;
    height = dims.height;
    
    if (simulation) {
        simulation.force('center', d3.forceCenter(width / 2, height / 2));
        simulation.alpha(0.3).restart();
    }
    
    // Close side panel on mobile when resizing
    if (window.innerWidth <= 768) {
        closePanel();
    }
});

// Initialize
loadGraph();
