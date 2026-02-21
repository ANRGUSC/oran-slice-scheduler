/**
 * DAG visualization using Plotly.
 */

class DAGVisualization {
    constructor(containerId) {
        this.containerId = containerId;
        this.dagStructure = null;
        this.taskStatus = {};
        this.initialized = false;
    }

    /**
     * Initialize the DAG visualization with structure.
     */
    init(dagStructure) {
        this.dagStructure = dagStructure;

        // Initialize all tasks as pending
        dagStructure.nodes.forEach(node => {
            this.taskStatus[node] = 'pending';
        });

        this._render();
        this.initialized = true;
    }

    /**
     * Update task status and re-render.
     */
    updateTaskStatus(task, status) {
        if (!this.initialized) return;

        this.taskStatus[task] = status;
        this._render();
    }

    /**
     * Reset all tasks to pending.
     */
    resetStatus() {
        if (!this.initialized) return;

        Object.keys(this.taskStatus).forEach(task => {
            this.taskStatus[task] = 'pending';
        });
        this._render();
    }

    /**
     * Get color for task status.
     */
    _getStatusColor(status) {
        const colors = {
            'pending': '#606060',
            'waiting': '#ffaa00',
            'active': '#00d9ff',
            'complete': '#00ff88'
        };
        return colors[status] || colors['pending'];
    }

    /**
     * Render the DAG.
     */
    _render() {
        if (!this.dagStructure) return;

        const positions = this.dagStructure.positions;
        const nodes = this.dagStructure.nodes;
        const edges = this.dagStructure.edges;

        // Node trace
        const nodeX = [];
        const nodeY = [];
        const nodeColors = [];
        const nodeText = [];

        nodes.forEach(node => {
            const pos = positions[node];
            nodeX.push(pos.x);
            nodeY.push(pos.y);
            nodeColors.push(this._getStatusColor(this.taskStatus[node]));
            nodeText.push(`${node}<br>Status: ${this.taskStatus[node]}`);
        });

        const nodeTrace = {
            x: nodeX,
            y: nodeY,
            mode: 'markers+text',
            type: 'scatter',
            text: nodes,
            textposition: 'middle center',
            textfont: {
                color: '#ffffff',
                size: 14,
                family: 'Segoe UI, sans-serif'
            },
            marker: {
                size: 50,
                color: nodeColors,
                line: {
                    color: '#ffffff',
                    width: 2
                }
            },
            hoverinfo: 'text',
            hovertext: nodeText
        };

        // Edge traces
        const edgeTraces = [];
        edges.forEach(edge => {
            const sourcePos = positions[edge.source];
            const targetPos = positions[edge.target];

            // Calculate offset for arrow (so it doesn't overlap with nodes)
            const dx = targetPos.x - sourcePos.x;
            const dy = targetPos.y - sourcePos.y;
            const dist = Math.sqrt(dx * dx + dy * dy);
            const offsetX = (dx / dist) * 0.15;
            const offsetY = (dy / dist) * 0.15;

            edgeTraces.push({
                x: [sourcePos.x + offsetX, targetPos.x - offsetX],
                y: [sourcePos.y + offsetY, targetPos.y - offsetY],
                mode: 'lines',
                type: 'scatter',
                line: {
                    color: '#4a4a6a',
                    width: 2
                },
                hoverinfo: 'none'
            });
        });

        const layout = {
            showlegend: false,
            hovermode: 'closest',
            xaxis: {
                showgrid: false,
                zeroline: false,
                showticklabels: false,
                range: [-0.5, 5.5]
            },
            yaxis: {
                showgrid: false,
                zeroline: false,
                showticklabels: false,
                range: [-0.5, 2.5]
            },
            margin: { l: 20, r: 20, t: 20, b: 20 },
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)'
        };

        const config = {
            displayModeBar: false,
            responsive: true
        };

        Plotly.react(this.containerId, [...edgeTraces, nodeTrace], layout, config);
    }
}

// Global DAG visualization instance
const dagViz = new DAGVisualization('dag-container');
