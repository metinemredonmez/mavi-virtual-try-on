'use client';

import Link from 'next/link';

export default function HomePage() {
  return (
    <main className="min-h-screen bg-gradient-to-b from-slate-900 to-slate-800">
      {/* Hero Section */}
      <section className="container mx-auto px-6 py-20">
        <div className="text-center">
          <h1 className="text-5xl md:text-7xl font-bold text-white mb-6">
            Virtual <span className="text-blue-500">Try-On</span>
          </h1>
          <p className="text-xl text-gray-300 mb-8 max-w-2xl mx-auto">
            AI-powered virtual clothing try-on platform. See how clothes look on you before you buy.
          </p>
          <div className="flex gap-4 justify-center">
            <Link
              href="/tryon"
              className="bg-blue-600 hover:bg-blue-700 text-white px-8 py-4 rounded-lg font-semibold text-lg transition"
            >
              Try Now
            </Link>
            <Link
              href="/demo"
              className="border border-white/30 hover:bg-white/10 text-white px-8 py-4 rounded-lg font-semibold text-lg transition"
            >
              Book Demo
            </Link>
          </div>
        </div>
      </section>

      {/* Features */}
      <section className="container mx-auto px-6 py-20">
        <div className="grid md:grid-cols-3 gap-8">
          <FeatureCard
            icon="🎯"
            title="High Accuracy"
            description="90%+ size accuracy with AI-powered body analysis"
          />
          <FeatureCard
            icon="⚡"
            title="Fast Processing"
            description="Get results in 3-5 seconds with GPU acceleration"
          />
          <FeatureCard
            icon="🎤"
            title="Voice Control"
            description="Try clothes with voice commands - speak to try!"
          />
        </div>
      </section>

      {/* Stats */}
      <section className="container mx-auto px-6 py-20">
        <div className="grid md:grid-cols-4 gap-8 text-center">
          <StatCard value="+40%" label="Conversion Rate" />
          <StatCard value="-50%" label="Return Rate" />
          <StatCard value="3s" label="Processing Time" />
          <StatCard value="1M+" label="Try-Ons Daily" />
        </div>
      </section>

      {/* CTA */}
      <section className="container mx-auto px-6 py-20">
        <div className="bg-blue-600 rounded-2xl p-12 text-center">
          <h2 className="text-3xl font-bold text-white mb-4">
            Ready to Transform Your E-Commerce?
          </h2>
          <p className="text-blue-100 mb-8">
            Join leading fashion brands using Virtual Try-On
          </p>
          <Link
            href="/demo"
            className="bg-white text-blue-600 px-8 py-4 rounded-lg font-semibold text-lg hover:bg-gray-100 transition"
          >
            Request Demo
          </Link>
        </div>
      </section>
    </main>
  );
}

function FeatureCard({ icon, title, description }: { icon: string; title: string; description: string }) {
  return (
    <div className="bg-white/5 rounded-xl p-6 hover:bg-white/10 transition">
      <div className="text-4xl mb-4">{icon}</div>
      <h3 className="text-xl font-semibold text-white mb-2">{title}</h3>
      <p className="text-gray-400">{description}</p>
    </div>
  );
}

function StatCard({ value, label }: { value: string; label: string }) {
  return (
    <div>
      <div className="text-4xl font-bold text-blue-500 mb-2">{value}</div>
      <div className="text-gray-400">{label}</div>
    </div>
  );
}
