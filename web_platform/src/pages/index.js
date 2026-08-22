import React, { useState } from 'react';
import Head from 'next/head';
import benchmarkData from '../data/benchmarkData.json';
import {
  ShieldAlert,
  Activity,
  BarChart3,
  UploadCloud,
  CheckCircle2,
  AlertTriangle,
  FileSpreadsheet,
  Terminal,
  Cpu,
  Layers,
  Database
} from 'lucide-react';

import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  BarChart,
  Bar
} from 'recharts';

export default function Home() {
  const [activeTab, setActiveTab] = useState('leaderboard');
  const [selectedModality, setSelectedModality] = useState('All');
  const [selectedModelId, setSelectedModelId] = useState('Virchow2');
  
  // Submission Form State
  const [hfModelId, setHfModelId] = useState('');
  const [submitModality, setSubmitModality] = useState('Pathology');
  const [submitStatus, setSubmitStatus] = useState(null);

  const models = benchmarkData.models || [];
  const sweeps = benchmarkData.sweeps || {};

  const filteredModels = selectedModality === 'All' 
    ? models 
    : models.filter(m => m.modality === selectedModality);

  const currentSweepData = sweeps[selectedModelId] || [];

  const handleSubmitModel = (e) => {
    e.preventDefault();
    if (!hfModelId) return;
    setSubmitStatus('Submitting audit request to OncoShift pipeline...');
    setTimeout(() => {
      setSubmitStatus(`Success! Job queued for ${hfModelId} (${submitModality}). Audit report will be generated shortly.`);
      setHfModelId('');
    }, 1200);
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 font-sans">
      <Head>
        <title>OncoShift — Enterprise Health AI Robustness & Safety Auditing</title>
        <meta name="description" content="Multi-Modal Health AI Foundation Model Safety & Robustness Auditing Platform" />
        <link rel="icon" href="/favicon.ico" />
      </Head>

      {/* Navigation Bar */}
      <nav className="border-b border-slate-800 bg-slate-900/80 backdrop-blur sticky top-0 z-50 px-6 py-4">
        <div className="max-w-7xl mx-auto flex items-center justify-between">
          <div className="flex items-center space-x-3">
            <div className="p-2 bg-blue-600 rounded-lg text-white shadow-lg shadow-blue-500/20">
              <ShieldAlert className="w-6 h-6" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-white flex items-center gap-2">
                OncoShift <span className="text-xs px-2 py-0.5 rounded-full bg-blue-500/20 text-blue-400 border border-blue-500/30">v0.1.0-SDK</span>
              </h1>
              <p className="text-xs text-slate-400">Enterprise Medical AI Safety & Robustness Engine</p>
            </div>
          </div>

          <div className="flex items-center space-x-2 bg-slate-800/60 p-1.5 rounded-xl border border-slate-700/50">
            <button
              onClick={() => setActiveTab('leaderboard')}
              className={`px-4 py-2 text-sm font-medium rounded-lg transition-all ${
                activeTab === 'leaderboard'
                  ? 'bg-blue-600 text-white shadow'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <FileSpreadsheet className="w-4 h-4 inline mr-2" />
              Live Leaderboard
            </button>
            <button
              onClick={() => setActiveTab('stresstester')}
              className={`px-4 py-2 text-sm font-medium rounded-lg transition-all ${
                activeTab === 'stresstester'
                  ? 'bg-blue-600 text-white shadow'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Activity className="w-4 h-4 inline mr-2" />
              Stress-Tester
            </button>
            <button
              onClick={() => setActiveTab('submit')}
              className={`px-4 py-2 text-sm font-medium rounded-lg transition-all ${
                activeTab === 'submit'
                  ? 'bg-blue-600 text-white shadow'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <UploadCloud className="w-4 h-4 inline mr-2" />
              Submit Model
            </button>
          </div>
        </div>
      </nav>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-6 py-8">
        {/* Hero Header */}
        <div className="mb-10 p-8 rounded-2xl bg-gradient-to-r from-slate-900 via-blue-950/40 to-slate-900 border border-slate-800 relative overflow-hidden">
          <div className="absolute right-0 top-0 w-96 h-96 bg-blue-500/10 rounded-full blur-3xl -z-10" />
          <div className="max-w-3xl">
            <div className="inline-flex items-center space-x-2 px-3 py-1 rounded-full bg-blue-500/10 border border-blue-500/20 text-blue-400 text-xs font-semibold mb-4">
              <Layers className="w-3.5 h-3.5" />
              <span>Multi-Modal Auditing Harness (Pathology • Radiology • EHR)</span>
            </div>
            <h2 className="text-3xl sm:text-4xl font-extrabold tracking-tight text-white mb-4">
              OncoShift: Enterprise Safety & Robustness Auditing for Medical AI Foundation Models
            </h2>
            <p className="text-slate-300 text-base leading-relaxed mb-6">
              Quantifying latent space representation collapse, Brier score calibration degradation, and clinical Net Benefit failure under distribution shift across 10 open-source health foundation backbones.
            </p>
            <div className="flex flex-wrap gap-4 text-xs text-slate-400">
              <span className="flex items-center gap-1 bg-slate-800/80 px-3 py-1.5 rounded-lg border border-slate-700">
                <Cpu className="w-4 h-4 text-blue-400" /> N = 1,000 Cohort Evaluated
              </span>
              <span className="flex items-center gap-1 bg-slate-800/80 px-3 py-1.5 rounded-lg border border-slate-700">
                <Database className="w-4 h-4 text-emerald-400" /> 10 Foundation Models Audited
              </span>
              <span className="flex items-center gap-1 bg-slate-800/80 px-3 py-1.5 rounded-lg border border-slate-700">
                <Terminal className="w-4 h-4 text-purple-400" /> Python SDK: <code className="text-slate-200 ml-1">pip install oncoshift</code>
              </span>
            </div>
          </div>
        </div>

        {/* TAB 1: LIVE LEADERBOARD */}
        {activeTab === 'leaderboard' && (
          <div className="space-y-6">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-xl font-bold text-white">Multi-Model Robustness Leaderboard</h3>
                <p className="text-xs text-slate-400">Rankings evaluated under maximal simulated distribution shift (&epsilon; = 1.0)</p>
              </div>

              {/* Modality Filter Pills */}
              <div className="flex space-x-2 bg-slate-900 p-1 rounded-lg border border-slate-800 text-xs">
                {['All', 'Pathology', 'Radiology', 'EHR'].map(mod => (
                  <button
                    key={mod}
                    onClick={() => setSelectedModality(mod)}
                    className={`px-3 py-1.5 rounded-md font-medium transition ${
                      selectedModality === mod
                        ? 'bg-blue-600 text-white'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {mod}
                  </button>
                ))}
              </div>
            </div>

            {/* Table */}
            <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/60 shadow-xl">
              <table className="w-full text-left text-sm text-slate-300">
                <thead className="bg-slate-950/80 text-xs uppercase text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="px-6 py-4">Foundation Model</th>
                    <th className="px-6 py-4">Modality</th>
                    <th className="px-6 py-4">Wasserstein Shift (W1) &uarr;</th>
                    <th className="px-6 py-4">Brier Reliability &darr;</th>
                    <th className="px-6 py-4">Rel (TTA) &darr;</th>
                    <th className="px-6 py-4">Net Benefit (pt = 0.30) &uarr;</th>
                    <th className="px-6 py-4">Attribution (rho attn)</th>
                    <th className="px-6 py-4">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {filteredModels.map(m => (
                    <tr key={m.id} className="hover:bg-slate-800/40 transition">
                      <td className="px-6 py-4 font-semibold text-white flex items-center space-x-2">
                        <span>{m.name}</span>
                      </td>
                      <td className="px-6 py-4">
                        <span className={`inline-block px-2.5 py-0.5 text-xs font-semibold rounded-full border ${
                          m.modality === 'Pathology' ? 'bg-purple-500/10 text-purple-400 border-purple-500/20' :
                          m.modality === 'Radiology' ? 'bg-blue-500/10 text-blue-400 border-blue-500/20' :
                          'bg-emerald-500/10 text-emerald-400 border-emerald-500/20'
                        }`}>
                          {m.modality}
                        </span>
                      </td>
                      <td className="px-6 py-4 font-mono">{m.w1.toFixed(4)}</td>
                      <td className="px-6 py-4 font-mono text-amber-400">{m.brier_rel.toFixed(4)}</td>
                      <td className="px-6 py-4 font-mono text-emerald-400">{m.brier_rel_tta.toFixed(4)}</td>
                      <td className="px-6 py-4 font-mono">{m.net_benefit.toFixed(4)}</td>
                      <td className="px-6 py-4 font-mono">{m.spearman_rho.toFixed(4)}</td>
                      <td className="px-6 py-4">
                        <span className="inline-flex items-center text-xs text-emerald-400 bg-emerald-500/10 px-2 py-0.5 rounded border border-emerald-500/20">
                          <CheckCircle2 className="w-3.5 h-3.5 mr-1" /> Audited
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* TAB 2: INTERACTIVE STRESS-TESTER */}
        {activeTab === 'stresstester' && (
          <div className="space-y-8">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-xl font-bold text-white">Interactive Latent Shift Stress-Tester</h3>
                <p className="text-xs text-slate-400">Simulate Wasserstein distance decay (W1) vs Net Benefit collapse across perturbation levels (ε)</p>
              </div>

              {/* Model Select */}
              <div className="flex items-center space-x-3">
                <label className="text-xs font-semibold text-slate-400">Select Model:</label>
                <select
                  value={selectedModelId}
                  onChange={(e) => setSelectedModelId(e.target.value)}
                  className="bg-slate-900 border border-slate-700 text-white text-xs rounded-lg px-3 py-2 focus:ring-2 focus:ring-blue-500 focus:outline-none"
                >
                  {models.map(m => (
                    <option key={m.id} value={m.id}>{m.name} ({m.modality})</option>
                  ))}
                </select>
              </div>
            </div>

            {/* Recharts Grid */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
              {/* Chart 1: W1 vs Net Benefit */}
              <div className="p-6 rounded-xl border border-slate-800 bg-slate-900/80 shadow-lg">
                <h4 className="text-sm font-semibold text-white mb-1 flex items-center gap-2">
                  <BarChart3 className="w-4 h-4 text-blue-400" />
                  Wasserstein Distance (W1) & Net Benefit Collapse
                </h4>
                <p className="text-xs text-slate-400 mb-6">Model: <strong className="text-white">{selectedModelId}</strong></p>

                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={currentSweepData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                      <XAxis dataKey="eps" stroke="#94a3b8" label={{ value: 'Epsilon Shift (ε)', position: 'insideBottom', offset: -5 }} />
                      <YAxis stroke="#94a3b8" />
                      <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '0.5rem' }} />
                      <Legend />
                      <Line type="monotone" dataKey="w1" name="W1 Distance" stroke="#3b82f6" strokeWidth={2} dot={{ r: 4 }} />
                      <Line type="monotone" dataKey="net_benefit" name="Net Benefit @ 30" stroke="#f59e0b" strokeWidth={2} dot={{ r: 4 }} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Chart 2: Calibration Penalty Bar Chart */}
              <div className="p-6 rounded-xl border border-slate-800 bg-slate-900/80 shadow-lg">
                <h4 className="text-sm font-semibold text-white mb-1 flex items-center gap-2">
                  <AlertTriangle className="w-4 h-4 text-amber-400" />
                  Brier Reliability Calibration Error
                </h4>
                <p className="text-xs text-slate-400 mb-6">Higher values indicate severe calibration failure under shift</p>

                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={currentSweepData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                      <XAxis dataKey="eps" stroke="#94a3b8" />
                      <YAxis stroke="#94a3b8" />
                      <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '0.5rem' }} />
                      <Legend />
                      <Bar dataKey="brier_rel" name="Brier Reliability Error" fill="#ef4444" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* TAB 3: MODEL SUBMISSION PORTAL */}
        {activeTab === 'submit' && (
          <div className="max-w-2xl mx-auto space-y-6">
            <div>
              <h3 className="text-xl font-bold text-white">Automated Model Auditing Portal</h3>
              <p className="text-xs text-slate-400">Submit a Hugging Face model repo ID or PyTorch weight checkpoint for automated OncoShift safety auditing</p>
            </div>

            <div className="p-8 rounded-2xl border border-slate-800 bg-slate-900/80 shadow-xl">
              <form onSubmit={handleSubmitModel} className="space-y-6">
                <div>
                  <label className="block text-xs font-semibold text-slate-300 mb-2">
                    Hugging Face Model Repository ID / Checkpoint URI
                  </label>
                  <input
                    type="text"
                    required
                    placeholder="e.g. paige-ai/Virchow2 or MahmoodLab/UNI"
                    value={hfModelId}
                    onChange={(e) => setHfModelId(e.target.value)}
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-4 py-3 text-sm text-white focus:ring-2 focus:ring-blue-500 focus:outline-none"
                  />
                </div>

                <div>
                  <label className="block text-xs font-semibold text-slate-300 mb-2">
                    Target Medical Modality
                  </label>
                  <select
                    value={submitModality}
                    onChange={(e) => setSubmitModality(e.target.value)}
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-4 py-3 text-sm text-white focus:ring-2 focus:ring-blue-500 focus:outline-none"
                  >
                    <option value="Pathology">Pathology (Histopathology Whole Slide Tiles)</option>
                    <option value="Radiology">Radiology (Chest X-Ray / CT Radiographs)</option>
                    <option value="EHR">EHR (Longitudinal Clinical Sequences)</option>
                  </select>
                </div>

                <button
                  type="submit"
                  className="w-full bg-blue-600 hover:bg-blue-500 text-white font-semibold rounded-lg py-3 text-sm transition shadow-lg shadow-blue-500/20"
                >
                  Submit Model for OncoShift Audit
                </button>
              </form>

              {submitStatus && (
                <div className="mt-6 p-4 rounded-lg bg-blue-500/10 border border-blue-500/30 text-xs text-blue-300 flex items-start space-x-2">
                  <CheckCircle2 className="w-4 h-4 text-blue-400 flex-shrink-0 mt-0.5" />
                  <span>{submitStatus}</span>
                </div>
              )}
            </div>
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-800 bg-slate-950 py-8 mt-16 text-center text-xs text-slate-500">
        <div className="max-w-7xl mx-auto px-6 flex flex-col sm:flex-row items-center justify-between gap-4">
          <p>&copy; {new Date().getFullYear()} OncoShift. Created by Sharon Melhi. MIT Licensed.</p>
          <div className="flex space-x-4">
            <a href="https://github.com/Sharon-codes/Onco-Shift" target="_blank" rel="noreferrer" className="hover:text-slate-300 transition">
              GitHub Repository
            </a>
            <a href="https://github.com/Sharon-codes/Onco-Shift" target="_blank" rel="noreferrer" className="hover:text-slate-300 transition">
              Python SDK Docs
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}
