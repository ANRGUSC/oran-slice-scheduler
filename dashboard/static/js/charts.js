/**
 * Plotly chart management for the dashboard.
 */

class DashboardCharts {
    constructor() {
        this.chartConfig = {
            displayModeBar: false,
            responsive: true
        };

        this.darkLayout = {
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            font: { color: '#e8e8e8' },
            margin: { l: 50, r: 20, t: 30, b: 40 }
        };

        this.sliceColors = [
            '#00d9ff', '#ff6b6b', '#00ff88', '#ffaa00', '#b388ff',
            '#ff7eb3', '#7bed9f', '#70a1ff', '#ffa502', '#a29bfe'
        ];

        // Data storage
        this.taskMetrics = {};
        this.edgeData = {};
        this.kpiHistory = [];
    }

    /**
     * Initialize all charts.
     */
    init() {
        this._initComputeTimeChart();
        this._initDataIOChart();
        this._initEdgeChart();
        this._initThroughputChart();
        this._initQueueChart();
        this._initViolationsChart();
    }

    /**
     * Initialize compute time chart.
     */
    _initComputeTimeChart() {
        const tasks = ['T0', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7'];

        const trace = {
            x: tasks,
            y: new Array(tasks.length).fill(0),
            type: 'bar',
            marker: {
                color: '#00d9ff'
            }
        };

        const layout = {
            ...this.darkLayout,
            xaxis: { title: 'Task', color: '#a0a0a0' },
            yaxis: { title: 'Time (ms)', color: '#a0a0a0' }
        };

        Plotly.newPlot('compute-time-chart', [trace], layout, this.chartConfig);
    }

    /**
     * Initialize data I/O chart.
     */
    _initDataIOChart() {
        const tasks = ['T0', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7'];

        const traceIn = {
            name: 'Bytes In',
            x: tasks,
            y: new Array(tasks.length).fill(0),
            type: 'bar',
            marker: { color: '#00d9ff' }
        };

        const traceOut = {
            name: 'Bytes Out',
            x: tasks,
            y: new Array(tasks.length).fill(0),
            type: 'bar',
            marker: { color: '#00ff88' }
        };

        const layout = {
            ...this.darkLayout,
            barmode: 'group',
            xaxis: { title: 'Task', color: '#a0a0a0' },
            yaxis: { title: 'Bytes', color: '#a0a0a0' },
            legend: { orientation: 'h', y: 1.1 }
        };

        Plotly.newPlot('data-io-chart', [traceIn, traceOut], layout, this.chartConfig);
    }

    /**
     * Initialize edge data chart.
     */
    _initEdgeChart() {
        const edges = [
            'T0->T1', 'T0->T2', 'T0->T4', 'T0->T5',
            'T1->T3', 'T2->T4', 'T2->T5',
            'T3->T5', 'T4->T5', 'T5->T6', 'T6->T7'
        ];

        const trace = {
            x: edges,
            y: new Array(edges.length).fill(0),
            type: 'bar',
            marker: { color: '#7b2cbf' }
        };

        const layout = {
            ...this.darkLayout,
            xaxis: { title: 'Edge', color: '#a0a0a0', tickangle: -45 },
            yaxis: { title: 'Data (bits)', color: '#a0a0a0' }
        };

        Plotly.newPlot('edge-chart', [trace], layout, this.chartConfig);
    }

    /**
     * Initialize throughput chart.
     */
    _initThroughputChart() {
        const layout = {
            ...this.darkLayout,
            xaxis: { title: 'Loop', color: '#a0a0a0' },
            yaxis: { title: 'Throughput', color: '#a0a0a0' },
            legend: { orientation: 'h', y: 1.15 }
        };

        Plotly.newPlot('throughput-chart', [], layout, this.chartConfig);
    }

    /**
     * Initialize queue chart.
     */
    _initQueueChart() {
        const layout = {
            ...this.darkLayout,
            xaxis: { title: 'Loop', color: '#a0a0a0' },
            yaxis: { title: 'Mean Queue', color: '#a0a0a0' },
            legend: { orientation: 'h', y: 1.15 }
        };

        Plotly.newPlot('queue-chart', [], layout, this.chartConfig);
    }

    /**
     * Initialize violations chart.
     */
    _initViolationsChart() {
        const layout = {
            ...this.darkLayout,
            xaxis: { title: 'Loop', color: '#a0a0a0' },
            yaxis: { title: 'Violations', color: '#a0a0a0' },
            legend: { orientation: 'h', y: 1.15 }
        };

        Plotly.newPlot('violations-chart', [], layout, this.chartConfig);
    }

    /**
     * Update task metrics chart.
     */
    updateTaskMetrics(task, metrics) {
        this.taskMetrics[task] = metrics;

        const tasks = ['T0', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7'];
        const computeTimes = tasks.map(t => this.taskMetrics[t]?.compute_time_ms || 0);
        const bytesIn = tasks.map(t => this.taskMetrics[t]?.bytes_in || 0);
        const bytesOut = tasks.map(t => this.taskMetrics[t]?.bytes_out || 0);

        // Update compute time chart
        Plotly.update('compute-time-chart', { y: [computeTimes] }, {}, [0]);

        // Update data I/O chart
        Plotly.update('data-io-chart', { y: [bytesIn, bytesOut] }, {}, [0, 1]);
    }

    /**
     * Update edge data chart.
     */
    updateEdgeData(source, target, sizeBits) {
        const key = `${source}->${target}`;
        this.edgeData[key] = sizeBits;

        const edges = [
            'T0->T1', 'T0->T2', 'T0->T4', 'T0->T5',
            'T1->T3', 'T2->T4', 'T2->T5',
            'T3->T5', 'T4->T5', 'T5->T6', 'T6->T7'
        ];

        const values = edges.map(e => this.edgeData[e] || 0);
        Plotly.update('edge-chart', { y: [values] }, {}, [0]);
    }

    /**
     * Update KPI charts.
     */
    updateKPI(kpi, loopIdx) {
        this.kpiHistory.push({ ...kpi, loop_idx: loopIdx });

        // Build traces per slice
        const slices = new Set();
        this.kpiHistory.forEach(h => {
            Object.keys(h.throughput || {}).forEach(s => slices.add(parseInt(s)));
        });

        const sortedSlices = Array.from(slices).sort((a, b) => a - b);
        const loops = this.kpiHistory.map(h => h.loop_idx);

        // Throughput traces
        const throughputTraces = sortedSlices.map((slice, i) => ({
            name: `Slice ${slice}`,
            x: loops,
            y: this.kpiHistory.map(h => h.throughput?.[slice] || 0),
            type: 'scatter',
            mode: 'lines+markers',
            line: { color: this.sliceColors[i % this.sliceColors.length] }
        }));

        // Queue traces
        const queueTraces = sortedSlices.map((slice, i) => ({
            name: `Slice ${slice}`,
            x: loops,
            y: this.kpiHistory.map(h => h.mean_Q?.[slice] || 0),
            type: 'scatter',
            mode: 'lines+markers',
            line: { color: this.sliceColors[i % this.sliceColors.length] }
        }));

        // Violations traces
        const violationsTraces = sortedSlices.map((slice, i) => ({
            name: `Slice ${slice}`,
            x: loops,
            y: this.kpiHistory.map(h => h.violations?.[slice] || 0),
            type: 'scatter',
            mode: 'lines+markers',
            line: { color: this.sliceColors[i % this.sliceColors.length] }
        }));

        // Update all KPI charts
        Plotly.react('throughput-chart', throughputTraces, {
            ...this.darkLayout,
            xaxis: { title: 'Loop', color: '#a0a0a0' },
            yaxis: { title: 'Throughput', color: '#a0a0a0' },
            legend: { orientation: 'h', y: 1.15 }
        }, this.chartConfig);

        Plotly.react('queue-chart', queueTraces, {
            ...this.darkLayout,
            xaxis: { title: 'Loop', color: '#a0a0a0' },
            yaxis: { title: 'Mean Queue', color: '#a0a0a0' },
            legend: { orientation: 'h', y: 1.15 }
        }, this.chartConfig);

        Plotly.react('violations-chart', violationsTraces, {
            ...this.darkLayout,
            xaxis: { title: 'Loop', color: '#a0a0a0' },
            yaxis: { title: 'Violations', color: '#a0a0a0' },
            legend: { orientation: 'h', y: 1.15 }
        }, this.chartConfig);
    }

    /**
     * Load initial data from snapshot.
     */
    loadSnapshot(snapshot) {
        // Load task metrics
        if (snapshot.latest_metrics) {
            Object.entries(snapshot.latest_metrics).forEach(([task, metrics]) => {
                this.taskMetrics[task] = metrics;
            });
            this._updateTaskMetricsCharts();
        }

        // Load edge data
        if (snapshot.latest_edges) {
            Object.entries(snapshot.latest_edges).forEach(([edge, bits]) => {
                this.edgeData[edge] = bits;
            });
            this._updateEdgeChart();
        }

        // Load KPI history
        if (snapshot.kpi_history) {
            this.kpiHistory = snapshot.kpi_history.map(kpi => ({
                throughput: kpi.throughput,
                mean_Q: kpi.mean_Q,
                violations: kpi.violations,
                loop_idx: kpi.loop_idx
            }));
            if (this.kpiHistory.length > 0) {
                this._updateKPICharts();
            }
        }
    }

    /**
     * Reset all charts.
     */
    reset() {
        this.taskMetrics = {};
        this.edgeData = {};
        this.kpiHistory = [];
        this.init();
    }

    _updateTaskMetricsCharts() {
        const tasks = ['T0', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7'];
        const computeTimes = tasks.map(t => this.taskMetrics[t]?.compute_time_ms || 0);
        const bytesIn = tasks.map(t => this.taskMetrics[t]?.bytes_in || 0);
        const bytesOut = tasks.map(t => this.taskMetrics[t]?.bytes_out || 0);

        Plotly.update('compute-time-chart', { y: [computeTimes] }, {}, [0]);
        Plotly.update('data-io-chart', { y: [bytesIn, bytesOut] }, {}, [0, 1]);
    }

    _updateEdgeChart() {
        const edges = [
            'T0->T1', 'T0->T2', 'T0->T4', 'T0->T5',
            'T1->T3', 'T2->T4', 'T2->T5',
            'T3->T5', 'T4->T5', 'T5->T6', 'T6->T7'
        ];
        const values = edges.map(e => this.edgeData[e] || 0);
        Plotly.update('edge-chart', { y: [values] }, {}, [0]);
    }

    _updateKPICharts() {
        if (this.kpiHistory.length === 0) return;
        const lastKPI = this.kpiHistory[this.kpiHistory.length - 1];
        this.updateKPI(lastKPI, lastKPI.loop_idx);
    }
}

// Global charts instance
const charts = new DashboardCharts();
