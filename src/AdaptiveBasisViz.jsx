import React, { useState, useMemo } from 'react';
import {
    LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
    Legend, ResponsiveContainer, Scatter
} from 'recharts';
import { Info, TrendingUp, Activity, Zap, Eye, EyeOff } from 'lucide-react';

export default function AdaptiveBasisViz() {
    const [numBasis, setNumBasis] = useState(3);
    const [adaptationLevel, setAdaptationLevel] = useState(0.5);
    const [noiseLevel, setNoiseLevel] = useState(0.1);
    const [basisType, setBasisType] = useState('rbf');
    const [showBasisFunctions, setShowBasisFunctions] = useState(false);
    const [regularization, setRegularization] = useState(0.1);
    const [dataPoints, setDataPoints] = useState(51);

    // --- Generate sample noisy data
    const sampleData = useMemo(() => {
        const data = [];
        const step = 100 / (dataPoints - 1);
        for (let i = 0; i < dataPoints; i++) {
            const x = (i * step) / 100;
            const trueY = Math.sin(2 * Math.PI * x) + 0.5 * Math.cos(4 * Math.PI * x);
            const noise = (Math.random() - 0.5) * noiseLevel * 2;
            data.push({ x, y: trueY + noise, true: trueY });
        }
        return data;
    }, [noiseLevel, dataPoints]);

    // --- Basis Functions ---
    const rbf = (x, center, sigma) => Math.exp(-((x - center) ** 2) / (2 * sigma ** 2));
    const poly = (x, degree) => x ** degree; // simple polynomial basis
    const sigmoid = (x, center, scale) => 1 / (1 + Math.exp(-(x - center) * scale));

    // --- Fitted Curve Logic (Adaptive / Poly / Sigmoid)
    const fittedCurveWithWeights = useMemo(() => {
        const curve = [];
        const weights = [];
        const step = 0.01;
        const adaptiveScale = 5 + adaptationLevel * 10; // for sigmoid steepness

        for (let i = 0; i < numBasis; i++) {
            const center = i / Math.max(numBasis - 1, 1);
            const weight = (0.5 + adaptationLevel * 0.8) * (1 - regularization * 0.3);
            weights.push({ index: i, weight: weight.toFixed(3), center: center.toFixed(2), contribution: 0 });
        }

        for (let x = 0; x <= 1; x += step) {
            let y = 0;
            const basisValues = [];

            if (basisType === 'rbf') {
                const sigma = (1 / numBasis) * (1 + adaptationLevel * 0.5);
                for (let i = 0; i < numBasis; i++) {
                    const center = i / Math.max(numBasis - 1, 1);
                    const basis = rbf(x, center, sigma);
                    const weight = weights[i].weight;
                    const contribution = basis * weight * Math.sin(2 * Math.PI * (center + x)) * 0.7;
                    y += contribution;
                    basisValues.push(contribution);
                    weights[i].contribution += Math.abs(contribution);
                }
            } else if (basisType === 'poly') {
                // Fixed polynomial fit (non-adaptive)
                for (let i = 0; i < numBasis; i++) {
                    const degree = i + 1;
                    const basis = poly(x, degree);
                    const weight = (1 / (degree + 1)) * (1 - regularization * 0.5);
                    const contribution = basis * weight * Math.sin(2 * Math.PI * x);
                    y += contribution;
                    basisValues.push(contribution);
                }
            } else if (basisType === 'abi-dnn') {
                // Adaptive DNN-like using sigmoid activations
                for (let i = 0; i < numBasis; i++) {
                    const center = i / Math.max(numBasis - 1, 1);
                    const basis = sigmoid(x, center, adaptiveScale);
                    const weight = (1 - regularization * 0.4) * (0.8 + adaptationLevel * 0.3);
                    const contribution = weight * basis * Math.sin(2 * Math.PI * (x + center));
                    y += contribution;
                    basisValues.push(contribution);
                }
            }

            curve.push({ x, fitted: y, ...Object.fromEntries(basisValues.map((v, i) => [`basis${i}`, v])) });
        }

        return {
            curve,
            weights: weights.map(w => ({ ...w, contribution: w.contribution.toFixed(3) }))
        };
    }, [numBasis, adaptationLevel, basisType, regularization]);

    // --- Merge data for chart ---
    const chartData = useMemo(() => {
        const merged = {};
        sampleData.forEach(p => (merged[p.x.toFixed(2)] = { x: p.x, y: p.y, true: p.true }));
        fittedCurveWithWeights.curve.forEach(p => {
            const key = p.x.toFixed(2);
            if (merged[key]) merged[key].fitted = p.fitted;
            else merged[key] = p;
        });
        return Object.values(merged).sort((a, b) => a.x - b.x);
    }, [sampleData, fittedCurveWithWeights]);

    const basisColors = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#ec4899', '#14b8a6', '#f97316'];

    // --- COMPONENT RETURN ---
    return (
        <div className="w-full max-w-7xl mx-auto p-6 bg-gradient-to-br from-gray-900 via-slate-900 to-black min-h-screen text-white">
            <div className="mb-10 text-center">
                <h1 className="text-5xl font-bold bg-gradient-to-r from-blue-400 to-indigo-400 bg-clip-text text-transparent mb-3">
                    Adaptive Basis Functions Explorer
                </h1>
                <p className="text-gray-300 text-lg">Visualizing basis function approximation interactively</p>
            </div>

            {/* FUNCTION APPROXIMATION GRAPH FIRST */}
            <div className="backdrop-blur-md bg-white/10 border border-white/10 p-6 rounded-2xl shadow-2xl mb-10">
                <div className="flex justify-between items-center mb-4">
                    <h2 className="text-xl font-semibold flex items-center gap-2">
                        <TrendingUp className="w-5 h-5 text-blue-400" />
                        Function Approximation
                    </h2>
                    <button
                        onClick={() => setShowBasisFunctions(!showBasisFunctions)}
                        className="flex items-center gap-2 px-4 py-2 bg-blue-500/20 hover:bg-blue-500/30 text-blue-300 rounded-lg transition-all"
                    >
                        {showBasisFunctions ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                        {showBasisFunctions ? 'Hide' : 'Show'} Basis Functions
                    </button>
                </div>

                <ResponsiveContainer width="100%" height={450}>
                    <LineChart data={showBasisFunctions ? fittedCurveWithWeights.curve : chartData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                        <XAxis dataKey="x" stroke="#9ca3af" />
                        <YAxis stroke="#9ca3af" />
                        <Tooltip contentStyle={{ backgroundColor: 'rgba(30, 41, 59, 0.9)', color: 'white', borderRadius: '8px' }} />
                        <Legend />
                        {!showBasisFunctions && (
                            <>
                                <Line type="monotone" dataKey="true" stroke="#9ca3af" dot={false} strokeDasharray="5 5" strokeWidth={2} name="True Function" />
                                <Scatter dataKey="y" fill="#f87171" name="Noisy Data" opacity={0.7} />
                            </>
                        )}
                        <Line
                            type="monotone"
                            dataKey="fitted"
                            stroke={
                                basisType === 'poly'
                                    ? '#22c55e' // green
                                    : basisType === 'abi-dnn'
                                        ? '#eab308' // yellow
                                        : '#3b82f6' // blue for RBF
                            }
                            dot={false}
                            strokeWidth={3}
                            name={
                                basisType === 'poly'
                                    ? 'Fixed Polynomial Fit'
                                    : basisType === 'abi-dnn'
                                        ? 'Sigmoid DNN Fit'
                                        : 'Adaptive RBF Fit'
                            }
                        />
                        {showBasisFunctions &&
                            Array.from({ length: numBasis }, (_, i) => (
                                <Line
                                    key={i}
                                    type="monotone"
                                    dataKey={`basis${i}`}
                                    stroke={basisColors[i % basisColors.length]}
                                    dot={false}
                                    strokeWidth={1.5}
                                    opacity={0.7}
                                    name={`Basis ${i + 1}`}
                                />
                            ))}
                    </LineChart>
                </ResponsiveContainer>
            </div>

            {/* BELOW: Parameters and Metrics */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-8 mb-10">
                {/* Model Configuration */}
                <div className="backdrop-blur-md bg-white/10 border border-white/10 p-6 rounded-2xl">
                    <h3 className="text-xl font-bold mb-4 flex items-center gap-2">
                        <Activity className="w-6 h-6 text-blue-400" /> Model Configuration
                    </h3>
                    <div className="space-y-6">
                        <div>
                            <label className="block text-sm font-bold mb-2">Model Type</label>
                            <select
                                value={basisType}
                                onChange={e => setBasisType(e.target.value)}
                                className="w-full p-3 rounded-lg bg-slate-800 border border-slate-600 text-gray-100"
                            >
                                <option value="rbf">Radial Basis Functions (RBF)</option>
                                <option value="poly">Fixed Polynomial Basis</option>
                                <option value="abi-dnn">Sigmoid Adaptive DNN</option>
                            </select>
                        </div>

                        <div>
                            <label className="block text-sm font-bold mb-2">Number of Basis: {numBasis}</label>
                            <input type="range" min="2" max="10" value={numBasis} onChange={e => setNumBasis(+e.target.value)} className="w-full" />
                        </div>

                        <div>
                            <label className="block text-sm font-bold mb-2">Data Points: {dataPoints}</label>
                            <input type="range" min="20" max="100" step="10" value={dataPoints} onChange={e => setDataPoints(+e.target.value)} className="w-full" />
                        </div>
                    </div>
                </div>

                {/* Learning Parameters */}
                <div className="backdrop-blur-md bg-white/10 border border-white/10 p-6 rounded-2xl">
                    <h3 className="text-xl font-bold mb-4 flex items-center gap-2">
                        <Zap className="w-6 h-6 text-indigo-400" /> Learning Parameters
                    </h3>
                    <div className="space-y-6">
                        <div>
                            <label className="block text-sm font-bold mb-2">Adaptation Level: {(adaptationLevel * 100).toFixed(0)}%</label>
                            <input type="range" min="0" max="1" step="0.05" value={adaptationLevel} onChange={e => setAdaptationLevel(+e.target.value)} className="w-full" />
                        </div>

                        <div>
                            <label className="block text-sm font-bold mb-2">Regularization: {(regularization * 100).toFixed(0)}%</label>
                            <input type="range" min="0" max="0.5" step="0.05" value={regularization} onChange={e => setRegularization(+e.target.value)} className="w-full" />
                        </div>

                        <div>
                            <label className="block text-sm font-bold mb-2">Noise Level: {(noiseLevel * 100).toFixed(0)}%</label>
                            <input type="range" min="0" max="0.5" step="0.05" value={noiseLevel} onChange={e => setNoiseLevel(+e.target.value)} className="w-full" />
                        </div>
                    </div>
                </div>
            </div>
        </div>
    );
}
