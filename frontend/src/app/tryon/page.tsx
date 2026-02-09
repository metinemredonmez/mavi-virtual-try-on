'use client';

import { useState, useRef } from 'react';

export default function TryOnPage() {
  const [personImage, setPersonImage] = useState<string | null>(null);
  const [selectedGarment, setSelectedGarment] = useState<string | null>(null);
  const [resultImage, setResultImage] = useState<string | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleImageUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      const reader = new FileReader();
      reader.onload = (e) => setPersonImage(e.target?.result as string);
      reader.readAsDataURL(file);
    }
  };

  const handleTryOn = async () => {
    if (!personImage || !selectedGarment) return;
    setIsProcessing(true);
    // TODO: Call API
    setTimeout(() => {
      setResultImage(personImage); // Mock
      setIsProcessing(false);
    }, 3000);
  };

  const startVoiceCommand = () => {
    setIsListening(true);
    // TODO: Implement STT
    setTimeout(() => setIsListening(false), 3000);
  };

  const garments = [
    { id: '1', name: 'Slim Fit Jeans', image: '/garments/jeans1.jpg' },
    { id: '2', name: 'Regular Fit Jeans', image: '/garments/jeans2.jpg' },
    { id: '3', name: 'Skinny Jeans', image: '/garments/jeans3.jpg' },
    { id: '4', name: 'Wide Leg Jeans', image: '/garments/jeans4.jpg' },
  ];

  return (
    <div className="min-h-screen bg-slate-900 p-6">
      <div className="max-w-7xl mx-auto">
        {/* Header */}
        <header className="flex justify-between items-center mb-8">
          <h1 className="text-2xl font-bold">Virtual Try-On</h1>
          <button
            onClick={startVoiceCommand}
            className={`p-4 rounded-full ${isListening ? 'bg-red-500 animate-pulse' : 'bg-blue-600'}`}
          >
            🎤 {isListening ? 'Dinleniyor...' : 'Sesli Komut'}
          </button>
        </header>

        <div className="grid lg:grid-cols-3 gap-6">
          {/* Left: Upload */}
          <div className="bg-slate-800 rounded-xl p-6">
            <h2 className="text-lg font-semibold mb-4">1. Upload Your Photo</h2>
            <div
              onClick={() => fileInputRef.current?.click()}
              className="border-2 border-dashed border-slate-600 rounded-lg p-8 text-center cursor-pointer hover:border-blue-500 transition"
            >
              {personImage ? (
                <img src={personImage} alt="Person" className="max-h-64 mx-auto rounded" />
              ) : (
                <>
                  <div className="text-4xl mb-2">📸</div>
                  <p className="text-gray-400">Click to upload or drag & drop</p>
                </>
              )}
            </div>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={handleImageUpload}
              className="hidden"
            />
          </div>

          {/* Middle: Select Garment */}
          <div className="bg-slate-800 rounded-xl p-6">
            <h2 className="text-lg font-semibold mb-4">2. Select Garment</h2>
            <div className="grid grid-cols-2 gap-3">
              {garments.map((g) => (
                <div
                  key={g.id}
                  onClick={() => setSelectedGarment(g.id)}
                  className={`p-3 rounded-lg cursor-pointer transition ${
                    selectedGarment === g.id
                      ? 'ring-2 ring-blue-500 bg-slate-700'
                      : 'bg-slate-700/50 hover:bg-slate-700'
                  }`}
                >
                  <div className="aspect-square bg-slate-600 rounded mb-2" />
                  <p className="text-sm text-center">{g.name}</p>
                </div>
              ))}
            </div>
            <button
              onClick={handleTryOn}
              disabled={!personImage || !selectedGarment || isProcessing}
              className="w-full mt-4 bg-blue-600 hover:bg-blue-700 disabled:bg-slate-600 py-3 rounded-lg font-semibold transition"
            >
              {isProcessing ? 'Processing...' : 'Try On'}
            </button>
          </div>

          {/* Right: Result */}
          <div className="bg-slate-800 rounded-xl p-6">
            <h2 className="text-lg font-semibold mb-4">3. Result</h2>
            <div className="aspect-[3/4] bg-slate-700 rounded-lg flex items-center justify-center">
              {isProcessing ? (
                <div className="text-center">
                  <div className="animate-spin text-4xl mb-2">⚙️</div>
                  <p className="text-gray-400">AI is working...</p>
                </div>
              ) : resultImage ? (
                <img src={resultImage} alt="Result" className="max-h-full rounded" />
              ) : (
                <p className="text-gray-500">Result will appear here</p>
              )}
            </div>
            {resultImage && (
              <div className="flex gap-2 mt-4">
                <button className="flex-1 bg-green-600 py-2 rounded">Save</button>
                <button className="flex-1 bg-purple-600 py-2 rounded">Share</button>
              </div>
            )}
          </div>
        </div>

        {/* Voice Commands Help */}
        <div className="mt-8 bg-slate-800 rounded-xl p-6">
          <h3 className="font-semibold mb-3">🎤 Sesli Komutlar</h3>
          <div className="grid md:grid-cols-4 gap-4 text-sm text-gray-400">
            <div>"Bu jeansi dene"</div>
            <div>"Bir beden büyük göster"</div>
            <div>"Karşılaştır"</div>
            <div>"Kaydet"</div>
          </div>
        </div>
      </div>
    </div>
  );
}
