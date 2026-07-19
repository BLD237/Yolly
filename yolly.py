import pyttsx3 as px
import speech_recognition as sr
import json
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
with open('data/intents.json') as file:
    data = json.load(file)
model =  load_model("models/chat_model.keras")
with open("other/tokenizer.pkl", "rb") as f:
    tokenizer=pickle.load(f)
with open("other/label_encoder.pkl", "rb") as encoder_file:
    label_encoder=pickle.load(encoder_file)

def initialize_engine():
    engine =  px.init('sapi5')
    voices = engine.getProperty('voices')
    engine.setProperty('voice', voices[1].id) 
    rate =  engine.getProperty('rate')
    engine.setProperty('rate', rate - 50)
    volume = engine.getProperty('volume')
    engine.setProperty('volume', volume+0.25)
    return engine
def speak(text):
     engine = initialize_engine()
     engine.say(text)
     engine.runAndWait()
def command():
    r = sr.Recognizer()    
    with sr.Microphone() as source:
        r.adjust_for_ambient_noise(source, duration=0.5)
        print('listening....')
        r.pause_threshold = 1.0
        r.phrase_threshold = 0.3
        r.sample_rate = 48000
        r.dynamic_energy_threshold = True
        r.operation_timeout = 5 
        r.non_speaking_duration = 0.5
        r.dynamic_energy_adjustment = 2
        r.energy_threshold = 4000
        r.phrase_time_limit = 10
        # print(sr.Microphone.list_microphone_names())
        audio = r.listen(source)          
        try:
          print('recognizing')
          query = r.recognize_whisper(audio)
          padded_sequences = pad_sequences(tokenizer.texts_to_sequences([query]), maxlen=20, truncating='post')
          result = model.predict(padded_sequences)
          tag = label_encoder.inverse_transform([np.argmax(result)])
          for i in data['intents']:
                if i['tag'] == tag:
                    response = np.random.choice(i['responses'])
                    print(response)
                    speak(response)         
          print(f'User said : {query}\n')
        except sr.UnknownValueError:
            print('Could not understand')
        except sr.RequestError as e:
            print("error :{0}".format(e))
            return 'None'
if __name__ == '__main__':
    while True:     
       
        command()
        
        
    
        
        
    

    
    