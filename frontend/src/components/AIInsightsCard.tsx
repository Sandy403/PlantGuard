import { AIInsights } from "@/types/api";
import { Sparkles, AlertTriangle, Info, ShieldCheck, Stethoscope } from "lucide-react";

interface AIInsightsCardProps {
  insights: AIInsights;
}

export function AIInsightsCard({ insights }: AIInsightsCardProps) {
  const getSeverityColor = (severity: string) => {
    switch (severity.toLowerCase()) {
      case "low":
        return "bg-green-100 text-green-800 border-green-200";
      case "medium":
        return "bg-yellow-100 text-yellow-800 border-yellow-200";
      case "high":
        return "bg-red-100 text-red-800 border-red-200";
      default:
        return "bg-blue-100 text-blue-800 border-blue-200";
    }
  };

  return (
    <div className="card overflow-hidden border-indigo-200 bg-white shadow-lg animate-in fade-in slide-in-from-bottom-4 duration-500">
      {/* Header */}
      <div className="bg-gradient-to-r from-indigo-600 to-purple-600 px-6 py-4 flex items-center justify-between">
        <div className="flex items-center space-x-2 text-white">
          <Sparkles className="h-5 w-5" />
          <h2 className="text-xl font-bold">AI Detailed Insights</h2>
        </div>
        <span
          className={`px-3 py-1 rounded-full text-xs font-bold border ${getSeverityColor(
            insights.severity
          )}`}
        >
          {insights.severity} Severity
        </span>
      </div>

      <div className="p-6 space-y-6">
        {/* Disease & Cause */}
        <div>
          <h3 className="text-2xl font-bold text-gray-900 mb-2">
            {insights.disease_name}
          </h3>
          <div className="flex items-start space-x-3 p-4 bg-gray-50 rounded-lg border border-gray-100">
            <Info className="h-5 w-5 text-indigo-500 mt-1 flex-shrink-0" />
            <div>
              <h4 className="text-sm font-semibold text-gray-700 uppercase tracking-wider">
                Root Cause
              </h4>
              <p className="text-gray-600 leading-relaxed">{insights.cause}</p>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {/* Symptoms */}
          <div className="space-y-3">
            <div className="flex items-center space-x-2 text-amber-600">
              <AlertTriangle className="h-5 w-5" />
              <h4 className="font-bold uppercase text-sm tracking-widest">
                Symptoms
              </h4>
            </div>
            <ul className="space-y-2">
              {insights.symptoms.map((item, idx) => (
                <li key={idx} className="flex items-start space-x-2 text-gray-600 text-sm">
                  <span className="h-1.5 w-1.5 rounded-full bg-amber-400 mt-1.5 flex-shrink-0" />
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </div>

          {/* Treatment */}
          <div className="space-y-3">
            <div className="flex items-center space-x-2 text-blue-600">
              <Stethoscope className="h-5 w-5" />
              <h4 className="font-bold uppercase text-sm tracking-widest">
                Treatment
              </h4>
            </div>
            <ul className="space-y-2">
              {insights.treatment.map((item, idx) => (
                <li key={idx} className="flex items-start space-x-2 text-gray-600 text-sm">
                  <span className="h-1.5 w-1.5 rounded-full bg-blue-400 mt-1.5 flex-shrink-0" />
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </div>

          {/* Prevention */}
          <div className="space-y-3">
            <div className="flex items-center space-x-2 text-green-600">
              <ShieldCheck className="h-5 w-5" />
              <h4 className="font-bold uppercase text-sm tracking-widest">
                Prevention
              </h4>
            </div>
            <ul className="space-y-2">
              {insights.prevention.map((item, idx) => (
                <li key={idx} className="flex items-start space-x-2 text-gray-600 text-sm">
                  <span className="h-1.5 w-1.5 rounded-full bg-green-400 mt-1.5 flex-shrink-0" />
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>
      
      <div className="px-6 py-3 bg-gray-50 border-t border-gray-100 flex items-center justify-between">
        <p className="text-xs text-gray-400 italic">
          Powered by Llama 3.1 8B via Groq API
        </p>
      </div>
    </div>
  );
}
