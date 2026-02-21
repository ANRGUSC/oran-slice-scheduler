/**
 * WebSocket handler for real-time dashboard updates.
 */

class SocketHandler {
    constructor() {
        this.socket = null;
        this.connected = false;
        this.eventHandlers = {};
    }

    /**
     * Connect to the server.
     */
    connect() {
        this.socket = io();

        this.socket.on('connect', () => {
            this.connected = true;
            this._updateConnectionStatus(true);
            console.log('[Socket] Connected to server');
            this._emit('connected');
        });

        this.socket.on('disconnect', () => {
            this.connected = false;
            this._updateConnectionStatus(false);
            console.log('[Socket] Disconnected from server');
            this._emit('disconnected');
        });

        // DAG structure
        this.socket.on('dag_structure', (data) => {
            this._emit('dag_structure', data);
        });

        // Snapshot
        this.socket.on('snapshot', (data) => {
            this._emit('snapshot', data);
        });

        // Task events
        this.socket.on('task_status', (data) => {
            this._emit('task_status', data);
        });

        this.socket.on('task_complete', (data) => {
            this._emit('task_complete', data);
        });

        // Edge events
        this.socket.on('edge_data', (data) => {
            this._emit('edge_data', data);
        });

        // KPI events
        this.socket.on('kpi_update', (data) => {
            this._emit('kpi_update', data);
        });

        // Loop events
        this.socket.on('loop_start', (data) => {
            this._emit('loop_start', data);
        });

        this.socket.on('loop_complete', (data) => {
            this._emit('loop_complete', data);
        });
    }

    /**
     * Register an event handler.
     */
    on(event, handler) {
        if (!this.eventHandlers[event]) {
            this.eventHandlers[event] = [];
        }
        this.eventHandlers[event].push(handler);
    }

    /**
     * Request a snapshot from the server.
     */
    requestSnapshot() {
        if (this.socket) {
            this.socket.emit('request_snapshot');
        }
    }

    /**
     * Emit event to registered handlers.
     */
    _emit(event, data) {
        const handlers = this.eventHandlers[event] || [];
        handlers.forEach(handler => {
            try {
                handler(data);
            } catch (e) {
                console.error(`[Socket] Error in handler for ${event}:`, e);
            }
        });
    }

    /**
     * Update connection status UI.
     */
    _updateConnectionStatus(connected) {
        const indicator = document.getElementById('connection-indicator');
        const text = document.getElementById('connection-text');

        if (connected) {
            indicator.classList.remove('disconnected');
            indicator.classList.add('connected');
            text.textContent = 'Connected';
        } else {
            indicator.classList.remove('connected');
            indicator.classList.add('disconnected');
            text.textContent = 'Disconnected';
        }
    }
}

// Global socket handler instance
const socketHandler = new SocketHandler();
