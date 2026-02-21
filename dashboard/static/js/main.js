/**
 * Main entry point for the dashboard.
 */

class Dashboard {
    constructor() {
        this.loopCurrent = 0;
        this.loopTotal = 0;
        this.lastLoopTime = 0;
    }

    /**
     * Initialize the dashboard.
     */
    init() {
        // Initialize charts
        charts.init();

        // Set up socket event handlers
        this._setupSocketHandlers();

        // Connect to server
        socketHandler.connect();
    }

    /**
     * Set up socket event handlers.
     */
    _setupSocketHandlers() {
        // Connection events
        socketHandler.on('connected', () => {
            console.log('[Dashboard] Connected');
        });

        socketHandler.on('disconnected', () => {
            console.log('[Dashboard] Disconnected');
        });

        // DAG structure
        socketHandler.on('dag_structure', (data) => {
            dagViz.init(data);
        });

        // Snapshot (initial state)
        socketHandler.on('snapshot', (data) => {
            this._handleSnapshot(data);
        });

        // Task events
        socketHandler.on('task_status', (data) => {
            dagViz.updateTaskStatus(data.task, data.status);
        });

        socketHandler.on('task_complete', (data) => {
            dagViz.updateTaskStatus(data.task, 'complete');
            charts.updateTaskMetrics(data.task, data.metrics);
        });

        // Edge events
        socketHandler.on('edge_data', (data) => {
            charts.updateEdgeData(data.source, data.target, data.size_bits);
        });

        // KPI events
        socketHandler.on('kpi_update', (data) => {
            charts.updateKPI(data.kpi, data.loop_idx);
        });

        // Loop events
        socketHandler.on('loop_start', (data) => {
            this.loopCurrent = data.current;
            this.loopTotal = data.total;
            this._updateProgress();
            dagViz.resetStatus();
        });

        socketHandler.on('loop_complete', (data) => {
            this.loopCurrent = data.current;
            this.loopTotal = data.total;
            this.lastLoopTime = data.loop_time_ms;
            this._updateProgress();
            this._updateLastLoopTime();
        });
    }

    /**
     * Handle snapshot data.
     */
    _handleSnapshot(snapshot) {
        // Update loop info
        if (snapshot.loop_info) {
            this.loopCurrent = snapshot.loop_info.current;
            this.loopTotal = snapshot.loop_info.total;
            this._updateProgress();
        }

        // Update task status in DAG
        if (snapshot.task_status) {
            Object.entries(snapshot.task_status).forEach(([task, status]) => {
                dagViz.updateTaskStatus(task, status);
            });
        }

        // Load chart data
        charts.loadSnapshot(snapshot);

        // Update aggregate stats
        if (snapshot.aggregate_stats) {
            this._updateAggregateStats(snapshot.aggregate_stats);
        }
    }

    /**
     * Update progress bar and text.
     */
    _updateProgress() {
        const progressFill = document.getElementById('progress-fill');
        const loopCurrentEl = document.getElementById('loop-current');
        const loopTotalEl = document.getElementById('loop-total');

        const percent = this.loopTotal > 0
            ? (this.loopCurrent / this.loopTotal) * 100
            : 0;

        progressFill.style.width = `${percent}%`;
        loopCurrentEl.textContent = this.loopCurrent;
        loopTotalEl.textContent = this.loopTotal;
    }

    /**
     * Update last loop time display.
     */
    _updateLastLoopTime() {
        const el = document.getElementById('last-loop-time');
        el.textContent = `${this.lastLoopTime.toFixed(2)} ms`;
    }

    /**
     * Update aggregate stats cards.
     */
    _updateAggregateStats(stats) {
        const totalComputeEl = document.getElementById('total-compute-time');
        const totalBytesEl = document.getElementById('total-bytes');
        const taskExecutionsEl = document.getElementById('task-executions');

        if (stats.total_compute_time_ms !== undefined) {
            totalComputeEl.textContent = `${stats.total_compute_time_ms.toFixed(2)} ms`;
        }

        if (stats.total_bytes_transferred !== undefined) {
            const bytes = stats.total_bytes_transferred;
            if (bytes >= 1e9) {
                totalBytesEl.textContent = `${(bytes / 1e9).toFixed(2)} GB`;
            } else if (bytes >= 1e6) {
                totalBytesEl.textContent = `${(bytes / 1e6).toFixed(2)} MB`;
            } else if (bytes >= 1e3) {
                totalBytesEl.textContent = `${(bytes / 1e3).toFixed(2)} KB`;
            } else {
                totalBytesEl.textContent = `${bytes} B`;
            }
        }

        if (stats.total_task_executions !== undefined) {
            taskExecutionsEl.textContent = stats.total_task_executions;
        }
    }
}

// Initialize dashboard when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    const dashboard = new Dashboard();
    dashboard.init();
});
