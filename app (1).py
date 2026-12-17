import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title='TPT Analytics | Pulau Jawa', page_icon='📊', layout='wide')
ROOT = Path(__file__).resolve().parent / 'hasil'
FITUR = ['p0','rls','laju_pdrb','tpak_l','tpak_p']
LABEL = dict(zip(FITUR,['Penduduk miskin','Rata-rata lama sekolah','Laju PDRB ADHK','TPAK laki-laki','TPAK perempuan']))
st.markdown('''<style>
.stApp {background:#F5F6F8;color:#102344;font-family:Arial,sans-serif;}
[data-testid="stHeader"] {background:#F5F6F8;}
[data-testid="stSidebar"] {background:#062650;min-width:245px;}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,[data-testid="stSidebar"] p,[data-testid="stSidebar"] label {color:white!important;}
[data-testid="stSidebar"] [data-baseweb="select"] * {color:#102344!important;}
[data-testid="stSidebar"] hr {border-color:#385273;}
.block-container {padding-top:3rem;max-width:1600px;}
[data-testid="stMetric"] {background:white;border:1px solid #E1E5EB;border-top:3px solid #0866E9;border-radius:7px;padding:16px;min-height:112px;}
[data-testid="stMetricValue"] {color:#102344;font-weight:700;font-size:1.65rem;}
[data-testid="stMetricLabel"] p {color:#475569;font-size:.85rem;}
[data-testid="stVerticalBlockBorderWrapper"] {background:white;border-radius:7px;}
.hero {border-bottom:1px solid #DCE1E8;padding:0 0 18px;margin-bottom:14px;}
.hero h1 {color:#102344;font-size:1.85rem;margin:5px 0;padding:0;}
.hero p {color:#475569;margin:0;font-size:.9rem;}
.eyebrow {font-size:11px;letter-spacing:1.5px;font-weight:700;color:#0866E9;}
h2,h3 {color:#102344;font-family:Arial,sans-serif;}
</style>''',unsafe_allow_html=True)

@st.cache_resource
def muat():
    model = joblib.load(ROOT/'model/model_terbaik.joblib')
    with open(ROOT/'metadata_model.json') as f: meta=json.load(f)
    hold,fhold,shap_h,f26=[pd.read_csv(ROOT/'tabel'/x) for x in ['prediksi_holdout.csv','dasbor_fitur_holdout.csv','shap_holdout.csv','perkiraan_tpt_2026.csv']]
    s1=np.abs(model.predict(fhold[FITUR])-fhold['prediksi_pelatihan']).max()
    s2=np.abs(model.predict(f26[FITUR])-f26['perkiraan_tpt_2026']).max()
    return model,meta,hold,fhold,shap_h,f26,max(s1,s2)

model,meta,hold,fhold,shap_h,f26,selisih=muat()
with st.sidebar:
    st.title('TPT Analytics')
    st.caption('PULAU JAWA · DASHBOARD PENELITIAN')
    st.divider()
    st.markdown('**▦  Dashboard prediksi**')
    st.subheader('Filter analisis')
    mode=st.radio('Periode analisis',['Holdout 2025','Perkiraan 2026','Simulasi Prediksi'])
    sumber=fhold if mode=='Holdout 2025' else f26
    prov=st.selectbox('Provinsi',sorted(sumber['provinsi'].unique()))
    wil=st.selectbox('Kabupaten/Kota',sorted(sumber.loc[sumber['provinsi']==prov,'kab_kota'].unique()))
    st.divider()
    st.caption('Sumber indikator: Badan Pusat Statistik (BPS). Prediksi menggunakan lima indikator tahun sebelumnya.')

def pilih(df):
    return df.loc[(df['provinsi']==prov)&(df['kab_kota']==wil)].iloc[0] if 'provinsi' in df.columns else df.loc[df['kab_kota']==wil].iloc[0]
if mode == 'Simulasi Prediksi':
    st.markdown('<div class="hero"><div class="eyebrow">WHAT-IF ANALYSIS / PULAU JAWA</div><h1>Simulasi Prediksi TPT</h1><p>Estimasi berbasis skenario sosial ekonomi.</p></div>', unsafe_allow_html=True)
    st.subheader(wil)
    st.caption(prov)
    tahun = int(st.sidebar.number_input('Tahun prediksi', min_value=2027, max_value=2100, value=2027, step=1))
    awal = pilih(f26)
    acuan = pd.concat([fhold[FITUR], f26[FITUR]], ignore_index=True)
    st.info(f'Masukkan indikator tahun {tahun-1}. Nilai awal berasal dari data 2025, bukan data aktual tahun {tahun-1}.')
    batas = {'p0':(0.,100.),'rls':(0.,30.),'laju_pdrb':(None,None),'tpak_l':(0.,100.),'tpak_p':(0.,100.)}
    with st.container(border=True):
        st.subheader('Parameter sosial ekonomi')
        with st.form(f'simulasi_{prov}_{wil}_{tahun}'):
            cols = st.columns(2)
            nilai = {}
            for i,k in enumerate(FITUR):
                lo,hi=batas[k]
                default=float(awal[k]) if pd.notna(awal[k]) else None
                with cols[i%2]:
                    nilai[k]=st.number_input(LABEL[k]+(' (tahun)' if k=='rls' else ' (%)'), min_value=lo,max_value=hi,value=default,step=0.01,format='%.2f',key=f'{prov}_{wil}_{tahun}_{k}')
                    st.caption(f'Rentang data referensi 2024–2025: {acuan[k].min():.2f} – {acuan[k].max():.2f}')
            hitung=st.form_submit_button('Hitung prediksi TPT',type='primary')
    if hitung:
        if any(v is None or not np.isfinite(v) for v in nilai.values()):
            st.error('Lengkapi semua indikator dengan angka yang valid.')
        else:
            X=pd.DataFrame([nilai],columns=FITUR)
            pred=float(model.predict(X)[0])
            baseline=float(model.predict(awal[FITUR].to_frame().T.astype(float))[0])
            a,b,c=st.columns(3)
            a.metric(f'Simulasi TPT {tahun}',f'{pred:.2f}%')
            b.metric('Prediksi acuan 2026',f'{baseline:.2f}%')
            c.metric('Selisih terhadap acuan',f'{pred-baseline:+.2f} pp')
            luar=[LABEL[k] for k in FITUR if nilai[k]<acuan[k].min() or nilai[k]>acuan[k].max()]
            if luar: st.warning('Di luar rentang data referensi 2024–2025: '+', '.join(luar)+'. Ini bukan rentang pelatihan lengkap.')
            with st.container(border=True):
                st.subheader('Perbandingan skenario')
                df=pd.DataFrame({'Skenario':['Acuan 2026',f'Simulasi {tahun}'],'TPT (%)':[baseline,pred]})
                fig=px.bar(df,x='Skenario',y='TPT (%)',text_auto='.2f',color_discrete_sequence=['#0866E9'])
                fig.update_layout(paper_bgcolor='white',plot_bgcolor='white',font=dict(family='Arial',color='#102344'),height=320)
                st.plotly_chart(fig,use_container_width=True)
                profil=pd.DataFrame({'Indikator':[LABEL[k] for k in FITUR],'Acuan 2025':[awal[k] for k in FITUR],'Input skenario':[nilai[k] for k in FITUR]})
                st.dataframe(profil,hide_index=True,use_container_width=True)
            export=pd.DataFrame([{'provinsi':prov,'kab_kota':wil,'tahun_prediksi':tahun,'tahun_indikator':tahun-1,**nilai,'prediksi_tpt':pred,'prediksi_acuan_2026':baseline}])
            st.download_button('Unduh hasil simulasi (CSV)',export.to_csv(index=False),file_name=f'simulasi_tpt_{tahun}.csv',mime='text/csv')
    st.caption('Tahun dan wilayah bukan fitur model. Input identik menghasilkan prediksi identik. Hasil skenario bukan angka resmi atau proyeksi tervalidasi. Random Forest terbatas dalam ekstrapolasi. SHAP historis tidak digunakan untuk skenario baru.')
    with st.expander('Validasi model'):
        st.write(f'Model: {meta["model_terbaik"]}; selisih maksimum validasi: {selisih:.2e}')
        if selisih>1e-5: st.error('Hasil berbeda dari lingkungan pelatihan.')
    st.stop()

baris=pilih(sumber)
prediksi=float(model.predict(baris[FITUR].to_frame().T.astype(float))[0])
is_hold=mode=='Holdout 2025'
tahun=2025 if is_hold else 2026
s=pilih(shap_h if is_hold else f26)
st.markdown('''<div class="hero"><div class="eyebrow">SOCIOECONOMIC INTELLIGENCE / PULAU JAWA</div><h1>Prediksi Tingkat Pengangguran Terbuka</h1><p>Analisis prediktif dan interpretasi model machine learning tingkat kabupaten/kota.</p></div>''',unsafe_allow_html=True)
st.subheader(wil)
st.caption(f'{prov}  /  {mode}  /  Indikator tahun {tahun-1}')
if selisih>1e-5: st.error('Peringatan: hasil model berbeda dari lingkungan pelatihan. Periksa validasi teknis.')
a,b,c,d=st.columns(4)
d.metric("Model terbaik",str(meta["model_terbaik"]))
a.metric(f'Prediksi TPT {tahun}',f'{prediksi:.2f}%')
if is_hold:
    aktual=float(pilih(hold)['aktual_2025'])
    b.metric('TPT aktual 2025',f'{aktual:.2f}%')
    c.metric('Galat absolut',f'{abs(prediksi-aktual):.2f} pp')
else:
    b.metric('Tahun indikator',str(tahun-1))
    c.metric('Tahun prediksi',str(tahun))
st.write('')
kontrib=pd.DataFrame({'Indikator':[LABEL[x] for x in FITUR],'Nilai indikator':[float(baris[x]) for x in FITUR],'SHAP':[float(s[f'shap_{x}']) for x in FITUR]}).sort_values('SHAP')
kontrib['Arah']=np.where(kontrib['SHAP']>=0,'Menaikkan prediksi','Menurunkan prediksi')
left,right=st.columns([1.35,1])
with left:
    with st.container(border=True):
        st.subheader('Kontribusi indikator')
        st.caption(f'Interpretasi SHAP · Nilai dasar model: {float(s["nilai_dasar"]):.2f}%')
        fig=px.bar(kontrib,x='SHAP',y='Indikator',color='Arah',orientation='h',color_discrete_map={'Menaikkan prediksi':'#DC2626','Menurunkan prediksi':'#087F5B'},hover_data=['Nilai indikator'])
        fig.add_vline(x=0,line_color='#64748b',line_width=1)
        fig.update_layout(height=350,margin=dict(l=0,r=10,t=10,b=10),paper_bgcolor='white',plot_bgcolor='white',font=dict(color='#173651'),legend=dict(orientation='h',y=-0.22),xaxis_title='Kontribusi terhadap prediksi (poin persentase)',yaxis_title=None)
        fig.update_xaxes(gridcolor='#e5edf4')
        st.plotly_chart(fig,use_container_width=True)
with right:
    with st.container(border=True):
        st.subheader('Profil indikator')
        profil=pd.DataFrame({'Indikator':[LABEL[x] for x in FITUR], 'Nilai':[f"{float(baris[x]):.2f} {'tahun' if x=='rls' else '%'}" for x in FITUR]})
        st.dataframe(profil,hide_index=True,use_container_width=True,height=215)
        st.caption(f'Data indikator tahun {tahun-1}')

with st.container(border=True):
    st.subheader('Perbandingan TPT antarwilayah')
    wilayah=sumber.loc[sumber['provinsi']==prov].copy()
    wilayah['Prediksi TPT']=model.predict(wilayah[FITUR])
    wilayah=wilayah.sort_values('Prediksi TPT')
    fig2=px.bar(wilayah,x='Prediksi TPT',y='kab_kota',orientation='h',color_discrete_sequence=['#0866E9'])
    fig2.update_traces(marker_color=['#062650' if w==wil else '#0866E9' for w in wilayah['kab_kota']])
    fig2.update_layout(height=max(280,24*len(wilayah)),margin=dict(l=0,r=15,t=10,b=10),paper_bgcolor='white',plot_bgcolor='white',font=dict(family='Arial',color='#102344'),xaxis_title='Prediksi TPT (%)',yaxis_title=None)
    fig2.update_xaxes(gridcolor='#E1E5EB')
    st.plotly_chart(fig2,use_container_width=True)
st.info('SHAP menjelaskan kontribusi indikator terhadap keluaran model, bukan hubungan sebab-akibat. Perkiraan 2026 bukan angka aktual resmi BPS.')
with st.expander('Detail data dan validasi model'):
    st.dataframe(kontrib[['Indikator','Nilai indikator','SHAP']].round(3),hide_index=True,use_container_width=True)
    st.write(f'Model terbaik: {meta["model_terbaik"]}')
    if selisih<=1e-5: st.success(f'Prediksi konsisten dengan lingkungan pelatihan. Selisih maksimum: {selisih:.1e}.')
    else: st.error(f'Selisih maksimum: {selisih:.3g}.')
st.caption('TPT Analytics • Dashboard penelitian • pp = poin persentase')
