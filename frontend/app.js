document.addEventListener('DOMContentLoaded', () => {
    // --- DOM References ---
    const loginView = document.getElementById('loginView');
    const mainAppView = document.getElementById('mainAppView');
    const usernameInput = document.getElementById('username');
    const passwordInput = document.getElementById('password');
    const loginBtn = document.getElementById('loginBtn');
    const skipBtn = document.getElementById('skipBtn');
    const loginError = document.getElementById('loginError');

    const chatHistory = document.getElementById('chatHistory');
    const textInput = document.getElementById('textInput');
    const sendBtn = document.getElementById('sendBtn');
    const langSelector = document.getElementById('langSelector');
    
    const recordBtn = document.getElementById('recordBtn');
    const recordingOverlay = document.getElementById('recordingOverlay');
    const uploadRecordBtn = document.getElementById('uploadRecordBtn');
    const loadingOverlay = document.getElementById('loadingOverlay');
    const stopSpeechBtn = document.getElementById('stopSpeechBtn');

    let mediaRecorder;
    let audioChunks = [];
    let audioBlob = null;

    // ============================================================
    // CREDENTIALS & SETTINGS INITIALIZATION
    // ============================================================
    function getStoredCredentials() {
        let username = localStorage.getItem('chat_username') || 'admin';
        let password = localStorage.getItem('chat_password') || 'password';
        let displayName = localStorage.getItem('chat_name') || 'User';
        let theme = localStorage.getItem('chat_theme') || 'dark';
        let creativity = localStorage.getItem('chat_creativity') || '0.7';
        let ttsEnabled = localStorage.getItem('chat_tts') === 'true';
        let strictRules = localStorage.getItem('chat_strict') !== 'false';
        
        return { username, password, displayName, theme, creativity, ttsEnabled, strictRules };
    }

    const config = getStoredCredentials();

    // DOM references for Settings & Account
    const navChatBtn = document.getElementById('navChatBtn');
    const navSettingsBtn = document.getElementById('navSettingsBtn');
    const navAccountBtn = document.getElementById('navAccountBtn');

    const chatSection = document.getElementById('chatSection');
    const settingsSection = document.getElementById('settingsSection');
    const accountSection = document.getElementById('accountSection');

    const accName = document.getElementById('accName');
    const accUsername = document.getElementById('accUsername');
    const accPassword = document.getElementById('accPassword');
    const accountAvatar = document.getElementById('accountAvatar');
    const accountDisplayName = document.getElementById('accountDisplayName');
    const headerUserAvatar = document.getElementById('headerUserAvatar');

    // Populate values
    if (accName) accName.value = config.displayName;
    if (accUsername) accUsername.value = config.username;
    if (accPassword) accPassword.value = config.password;
    if (accountDisplayName) accountDisplayName.textContent = config.displayName;
    
    const initialLetter = config.displayName ? config.displayName.trim().charAt(0).toUpperCase() : 'U';
    if (accountAvatar) accountAvatar.textContent = initialLetter;
    if (headerUserAvatar) headerUserAvatar.textContent = initialLetter;

    usernameInput.placeholder = `Username (${config.username})`;
    passwordInput.placeholder = `Password (${config.password})`;

    // ============================================================
    // LOGIN / NAVIGATION
    // ============================================================
    function showMainApp() {
        loginView.style.opacity = '0';
        loginView.style.pointerEvents = 'none';
        setTimeout(() => {
            loginView.classList.add('hidden');
            mainAppView.classList.remove('opacity-0', 'pointer-events-none');
            mainAppView.style.opacity = '1';
            mainAppView.style.pointerEvents = 'auto';
        }, 300);
    }

    loginBtn.addEventListener('click', () => {
        const stored = getStoredCredentials();
        if (usernameInput.value === stored.username && passwordInput.value === stored.password) {
            showMainApp();
        } else {
            loginError.classList.remove('hidden');
        }
    });

    skipBtn.addEventListener('click', () => showMainApp());

    document.getElementById('logoutBtn').addEventListener('click', () => {
        mainAppView.style.opacity = '0';
        mainAppView.style.pointerEvents = 'none';
        setTimeout(() => {
            loginView.classList.remove('hidden');
            loginView.style.opacity = '1';
            loginView.style.pointerEvents = 'auto';
            usernameInput.value = '';
            passwordInput.value = '';
            loginError.classList.add('hidden');
            // Reset to chat section when logging out
            switchView(chatSection, navChatBtn);
        }, 300);
    });

    // Switch View function
    function switchView(targetSection, activeBtn) {
        if (!targetSection) return;
        chatSection.classList.add('hidden');
        settingsSection.classList.add('hidden');
        accountSection.classList.add('hidden');

        targetSection.classList.remove('hidden');

        [navChatBtn, navSettingsBtn, navAccountBtn].forEach(btn => {
            if (btn) {
                btn.classList.remove('active', 'border-white/10', 'bg-white/[0.03]', 'text-slate-400');
                btn.classList.add('border-white/8', 'bg-white/[0.02]', 'text-slate-500');
            }
        });

        if (activeBtn) {
            activeBtn.classList.add('active', 'border-white/10', 'bg-white/[0.03]', 'text-slate-400');
            activeBtn.classList.remove('border-white/8', 'bg-white/[0.02]', 'text-slate-500');
        }
    }

    if (navChatBtn) navChatBtn.addEventListener('click', () => switchView(chatSection, navChatBtn));
    if (navSettingsBtn) navSettingsBtn.addEventListener('click', () => switchView(settingsSection, navSettingsBtn));
    if (navAccountBtn) navAccountBtn.addEventListener('click', () => switchView(accountSection, navAccountBtn));

    // ============================================================
    // SETTINGS PANEL ACTIONS
    // ============================================================
    const themeDarkBtn = document.getElementById('themeDarkBtn');
    const themeLightBtn = document.getElementById('themeLightBtn');

    function applyTheme(theme) {
        if (theme === 'light') {
            document.body.classList.add('light-mode');
            localStorage.setItem('chat_theme', 'light');
            if (themeLightBtn) {
                themeLightBtn.className = "flex-1 py-3 px-4 rounded-xl border border-[#0d9488] bg-[#0d9488]/10 text-[#0d9488] font-semibold text-sm flex items-center justify-center gap-2 transition-all duration-300";
            }
            if (themeDarkBtn) {
                themeDarkBtn.className = "flex-1 py-3 px-4 rounded-xl border border-white/10 bg-white/[0.02] text-slate-400 font-semibold text-sm flex items-center justify-center gap-2 transition-all duration-300 hover:bg-white/5";
            }
        } else {
            document.body.classList.remove('light-mode');
            localStorage.setItem('chat_theme', 'dark');
            if (themeDarkBtn) {
                themeDarkBtn.className = "flex-1 py-3 px-4 rounded-xl border border-[#5eead4] bg-[#5eead4]/10 text-[#5eead4] font-semibold text-sm flex items-center justify-center gap-2 transition-all duration-300";
            }
            if (themeLightBtn) {
                themeLightBtn.className = "flex-1 py-3 px-4 rounded-xl border border-white/10 bg-white/[0.02] text-slate-400 font-semibold text-sm flex items-center justify-center gap-2 transition-all duration-300 hover:bg-white/5";
            }
        }
    }

    if (themeDarkBtn) themeDarkBtn.addEventListener('click', () => applyTheme('dark'));
    if (themeLightBtn) themeLightBtn.addEventListener('click', () => applyTheme('light'));

    // Apply stored theme initial styles
    applyTheme(config.theme);

    const tempSlider = document.getElementById('tempSlider');
    const tempValueDisplay = document.getElementById('tempValueDisplay');

    if (tempSlider) {
        tempSlider.value = config.creativity;
        
        function updateSliderDisplay(val) {
            let label = "संतुलित";
            if (val <= 0.3) label = "सटीक";
            else if (val >= 0.8) label = "रचनात्मक";
            tempValueDisplay.textContent = `${val} (${label})`;
        }
        
        updateSliderDisplay(config.creativity);

        tempSlider.addEventListener('input', (e) => {
            const val = e.target.value;
            updateSliderDisplay(val);
            localStorage.setItem('chat_creativity', val);
        });
    }

    const ttsToggle = document.getElementById('ttsToggle');
    const strictRulesToggle = document.getElementById('strictRulesToggle');

    if (ttsToggle) {
        ttsToggle.checked = config.ttsEnabled;
        ttsToggle.addEventListener('change', (e) => {
            localStorage.setItem('chat_tts', e.target.checked);
        });
    }

    if (strictRulesToggle) {
        strictRulesToggle.checked = config.strictRules;
        strictRulesToggle.addEventListener('change', (e) => {
            localStorage.setItem('chat_strict', e.target.checked);
        });
    }

    const resetAllBtn = document.getElementById('resetAllBtn');
    if (resetAllBtn) {
        resetAllBtn.addEventListener('click', async () => {
            if (confirm('क्या आप सचमुच अपनी बातचीत का इतिहास साफ़ करना चाहते हैं?')) {
                chatHistory.innerHTML = '<div class="flex justify-center items-center h-full text-slate-600 italic font-light text-sm" id="emptyState">कोई बातचीत नहीं। नीचे टाइप करें या बोलें।</div>';
                try {
                    await fetch('/api/clear', { method: 'POST' });
                    alert('सफलतापूर्वक इतिहास साफ़ किया गया।');
                } catch (e) {
                    console.error(e);
                }
            }
        });
    }

    // ============================================================
    // ACCOUNT PANEL ACTIONS
    // ============================================================
    const saveAccountBtn = document.getElementById('saveAccountBtn');
    const accountSuccessMsg = document.getElementById('accountSuccessMsg');
    const accountErrorMsg = document.getElementById('accountErrorMsg');

    if (saveAccountBtn) {
        saveAccountBtn.addEventListener('click', () => {
            const nameVal = accName.value.trim();
            const userVal = accUsername.value.trim();
            const passVal = accPassword.value.trim();

            if (!nameVal || !userVal || !passVal) {
                accountErrorMsg.classList.remove('hidden');
                accountSuccessMsg.classList.add('hidden');
                setTimeout(() => accountErrorMsg.classList.add('hidden'), 3000);
                return;
            }

            localStorage.setItem('chat_name', nameVal);
            localStorage.setItem('chat_username', userVal);
            localStorage.setItem('chat_password', passVal);

            accountDisplayName.textContent = nameVal;
            
            const initials = nameVal.charAt(0).toUpperCase();
            accountAvatar.textContent = initials;
            headerUserAvatar.textContent = initials;

            // update login placeholders
            usernameInput.placeholder = `Username (${userVal})`;
            passwordInput.placeholder = `Password (${passVal})`;

            accountSuccessMsg.classList.remove('hidden');
            accountErrorMsg.classList.add('hidden');
            setTimeout(() => accountSuccessMsg.classList.add('hidden'), 3000);
        });
    }

    // ============================================================
    // TEXT-TO-SPEECH (TTS) AUDIO OUTPUT
    // ============================================================
    function playTTS(text) {
        const isTtsEnabled = localStorage.getItem('chat_tts') === 'true';
        if (!isTtsEnabled) return;

        if ('speechSynthesis' in window) {
            // Unlock queue and cancel any ongoing speech to prevent browser freeze bug
            window.speechSynthesis.resume();
            window.speechSynthesis.cancel();

            // Clean message of emojis, markdown, and all punctuation to prevent literal pronunciation
            const cleanText = text
                .replace(/[\uE000-\uF8FF]|\uD83C[\uDC00-\uDFFF]|\uD83D[\uDC00-\uDFFF]|[\u2011-\u26FF]|\uD83E[\uDD10-\uDDFF]/g, "")
                .replace(/[*#_`]/g, "")
                .replace(/[?,.!;:|\\/()\[\]{}|।\-"']/g, " ")
                .replace(/\s+/g, " ")
                .trim();

            if (!cleanText) return;

            const utterance = new SpeechSynthesisUtterance(cleanText);
            
            // Language selection based on drop-down value
            const selectedLang = langSelector.value;
            if (selectedLang === 'Hinglish') {
                utterance.lang = 'en-IN'; // Indian English voice
            } else {
                utterance.lang = 'hi-IN'; // Hindi voice
            }

            // Get all voices
            const voices = window.speechSynthesis.getVoices();
            let voice = voices.find(v => v.lang === utterance.lang);
            if (!voice) {
                // fallback
                voice = voices.find(v => v.lang.startsWith(utterance.lang.split('-')[0]));
            }
            if (voice) {
                utterance.voice = voice;
            }

            utterance.rate = 1.05; // Slightly faster for natural conversation rhythm
            utterance.pitch = 1.0;

            utterance.onstart = () => {
                if (stopSpeechBtn) stopSpeechBtn.classList.remove('hidden');
            };
            utterance.onend = () => {
                if (stopSpeechBtn) stopSpeechBtn.classList.add('hidden');
            };
            utterance.onerror = () => {
                if (stopSpeechBtn) stopSpeechBtn.classList.add('hidden');
            };

            window.speechSynthesis.speak(utterance);
        }
    }

    if (stopSpeechBtn) {
        stopSpeechBtn.addEventListener('click', () => {
            if ('speechSynthesis' in window) {
                window.speechSynthesis.resume();
                window.speechSynthesis.cancel();
            }
            stopSpeechBtn.classList.add('hidden');
        });
    }

    // ============================================================
    // CHAT — message rendering (user = RIGHT, bot = LEFT)
    // ============================================================
    function removeEmptyState() {
        const es = document.getElementById('emptyState');
        if (es) es.remove();
    }

    function appendMessage(role, text) {
        removeEmptyState();

        const row = document.createElement('div');
        row.className = 'w-full flex';

        const bubble = document.createElement('div');
        bubble.style.whiteSpace = 'pre-wrap';
        bubble.style.wordBreak = 'break-word';

        if (role === 'user') {
            // RIGHT aligned
            row.classList.add('justify-end');
            bubble.className = 'bubble-user max-w-[75%] px-5 py-3.5 rounded-[18px] rounded-br-[4px] text-sm font-medium tracking-wide';
            bubble.style.background = '#5eead4';
            bubble.style.color = '#0f172a';
            bubble.style.boxShadow = '0 2px 10px rgba(94,234,212,0.15)';
        } else {
            // LEFT aligned
            row.classList.add('justify-start');
            bubble.className = 'bubble-bot max-w-[75%] px-5 py-3.5 rounded-[18px] rounded-bl-[4px] text-sm font-medium tracking-wide leading-relaxed';
            bubble.style.background = 'rgba(30,41,59,0.8)';
            bubble.style.color = '#f1f5f9';
            bubble.style.border = '1px solid rgba(255,255,255,0.08)';
            bubble.style.boxShadow = '0 2px 10px rgba(0,0,0,0.2)';
            
            // Speak if it's the bot response
            playTTS(text);
        }

        bubble.textContent = text;
        row.appendChild(bubble);
        chatHistory.appendChild(row);
        chatHistory.scrollTop = chatHistory.scrollHeight;
    }

    function appendMicIndicator() {
        removeEmptyState();

        const row = document.createElement('div');
        row.className = 'w-full flex justify-end';

        const bubble = document.createElement('div');
        bubble.className = 'bubble-user flex items-center gap-2 px-5 py-3 rounded-[18px] rounded-br-[4px] text-sm font-medium';
        bubble.style.background = '#5eead4';
        bubble.style.color = '#0f172a';
        bubble.style.boxShadow = '0 2px 10px rgba(94,234,212,0.15)';
        bubble.innerHTML = '<span style="font-size:18px">🎤</span> <span style="opacity:0.7;font-size:12px">ध्वनि संदेश</span>';

        row.appendChild(bubble);
        chatHistory.appendChild(row);
        chatHistory.scrollTop = chatHistory.scrollHeight;
    }

    // ============================================================
    // SEND TEXT MESSAGE
    // ============================================================
    async function sendTextMessage() {
        const text = textInput.value.trim();
        if (!text) return;
        
        textInput.value = '';
        appendMessage('user', text);
        
        loadingOverlay.classList.remove('hidden');
        try {
            const res = await fetch('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ 
                    text: text, 
                    language: langSelector.value 
                })
            });
            const data = await res.json();
            appendMessage('bot', data.response);
        } catch (err) {
            console.error(err);
            appendMessage('bot', '⚠️ सर्वर से कनेक्ट नहीं हो पाया। कृपया पुनः प्रयास करें।');
        } finally {
            loadingOverlay.classList.add('hidden');
        }
    }

    sendBtn.addEventListener('click', sendTextMessage);
    textInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') sendTextMessage();
    });

    // ============================================================
    // SUGGESTION CHIPS — click to fill input
    // ============================================================
    document.querySelectorAll('.suggestion-box').forEach(chip => {
        chip.addEventListener('click', () => {
            textInput.value = chip.textContent;
            textInput.focus();
        });
    });

    // ============================================================
    // NEW CHAT — clear history
    // ============================================================
    document.getElementById('newChatBtn').addEventListener('click', async () => {
        chatHistory.innerHTML = '<div class="flex justify-center items-center h-full text-slate-600 italic font-light text-sm" id="emptyState">कोई बातचीत नहीं। नीचे टाइप करें या बोलें।</div>';
        // Go back to the main chat view (in case user was in Settings or Account view)
        switchView(chatSection, navChatBtn);
        // Cancel any active SpeechSynthesis
        if ('speechSynthesis' in window) {
            window.speechSynthesis.resume();
            window.speechSynthesis.cancel();
        }
        try {
            await fetch('/api/clear', { method: 'POST' });
        } catch (e) {
            console.error(e);
        }
    });

    // ============================================================
    // AUDIO RECORDING — cancel, pause/resume, send, timer
    // ============================================================
    const cancelRecordBtn = document.getElementById('cancelRecordBtn');
    const pauseRecordBtn = document.getElementById('pauseRecordBtn');
    const recordDot = document.getElementById('recordDot');
    const recordStatus = document.getElementById('recordStatus');
    const recordTimer = document.getElementById('recordTimer');

    let recordTimerInterval = null;
    let recordSeconds = 0;
    let isPaused = false;
    let activeStream = null;

    function startTimer() {
        recordSeconds = 0;
        recordTimer.textContent = '0:00';
        recordTimerInterval = setInterval(() => {
            if (!isPaused) {
                recordSeconds++;
                const m = Math.floor(recordSeconds / 60);
                const s = recordSeconds % 60;
                recordTimer.textContent = `${m}:${s.toString().padStart(2, '0')}`;
            }
        }, 1000);
    }

    function stopTimer() {
        clearInterval(recordTimerInterval);
        recordTimerInterval = null;
        recordSeconds = 0;
    }

    function resetRecordingUI() {
        recordingOverlay.classList.add('hidden');
        recordBtn.classList.remove('recording-active');
        isPaused = false;
        pauseRecordBtn.innerHTML = '⏸';
        recordStatus.textContent = 'रिकॉर्डिंग...';
        recordDot.classList.add('animate-pulse');
        recordDot.style.color = '';
        stopTimer();
    }

    function killStream() {
        if (activeStream) {
            activeStream.getTracks().forEach(t => t.stop());
            activeStream = null;
        }
    }

    // Start recording
    recordBtn.addEventListener('click', async () => {
        if ('speechSynthesis' in window) {
            window.speechSynthesis.resume();
            window.speechSynthesis.cancel();
        }
        try {
            activeStream = await navigator.mediaDevices.getUserMedia({ audio: true });
            mediaRecorder = new MediaRecorder(activeStream);
            audioChunks = [];
            audioBlob = null;
            isPaused = false;
            
            mediaRecorder.ondataavailable = e => audioChunks.push(e.data);
            mediaRecorder.onstop = () => {
                audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
            };
            
            mediaRecorder.start();
            recordingOverlay.classList.remove('hidden');
            recordBtn.classList.add('recording-active');
            startTimer();
        } catch (err) {
            alert('माइक्रोफ़ोन की अनुमति नहीं मिली।');
        }
    });

    // Cancel — discard recording entirely
    cancelRecordBtn.addEventListener('click', () => {
        if (mediaRecorder && mediaRecorder.state !== 'inactive') {
            mediaRecorder.stop();
        }
        killStream();
        audioBlob = null;
        audioChunks = [];
        resetRecordingUI();
    });

    // Pause / Resume toggle
    pauseRecordBtn.addEventListener('click', () => {
        if (!mediaRecorder || mediaRecorder.state === 'inactive') return;

        if (isPaused) {
            // Resume
            mediaRecorder.resume();
            isPaused = false;
            pauseRecordBtn.innerHTML = '⏸';
            recordStatus.textContent = 'रिकॉर्डिंग...';
            recordDot.classList.add('animate-pulse');
            recordDot.style.color = '';
        } else {
            // Pause
            mediaRecorder.pause();
            isPaused = true;
            pauseRecordBtn.innerHTML = '▶';
            recordStatus.textContent = 'रुका हुआ';
            recordDot.classList.remove('animate-pulse');
            recordDot.style.color = '#f59e0b';
        }
    });

    // Send — stop recording and upload
    uploadRecordBtn.addEventListener('click', async () => {
        if (mediaRecorder && mediaRecorder.state !== 'inactive') {
            mediaRecorder.stop();
        }
        
        killStream();
        resetRecordingUI();
        loadingOverlay.classList.remove('hidden');

        // Wait for blob to finalize
        await new Promise(r => setTimeout(r, 300));

        if (!audioBlob) {
            loadingOverlay.classList.add('hidden');
            return;
        }

        const formData = new FormData();
        formData.append('audio', audioBlob, 'recording.webm');
        formData.append('language', langSelector.value);

        try {
            const res = await fetch('/api/voice', {
                method: 'POST',
                body: formData
            });
            const data = await res.json();
            
            // Show a 🎤 mic indicator on the RIGHT (user) side
            appendMicIndicator();
            // Then show the AI response on the LEFT (bot) side
            appendMessage('bot', data.response);
        } catch (err) {
            console.error(err);
            appendMessage('bot', '⚠️ ऑडियो प्रोसेसिंग विफल। कृपया पुनः प्रयास करें।');
        } finally {
            loadingOverlay.classList.add('hidden');
            audioBlob = null;
        }
    });
});
