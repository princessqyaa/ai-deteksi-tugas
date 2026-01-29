"""
DetektifTugas - Sistem Deteksi Kembar (Plagiarism Checker)
============================================================
Aplikasi web untuk guru Indonesia mengecek kemiripan tugas siswa.

Fitur:
- Upload multiple files (.txt, .docx, .pdf)
- Deteksi kemiripan dengan TF-IDF & Cosine Similarity
- Visualisasi heatmap matriks kemiripan
- Daftar tersangka (similarity > 70%)
- Perbandingan teks side-by-side
- Download laporan (CSV/Excel)

Author: AI Engineer
Version: 1.0.0
"""

import streamlit as st
import pandas as pd
import numpy as np
import re
import io
from typing import Dict, List, Tuple

# Machine Learning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# File Handling
from docx import Document
import PyPDF2

# Visualization
import altair as alt

# ============================================================
# KONFIGURASI APLIKASI
# ============================================================

# Page configuration
st.set_page_config(
    page_title="DetektifTugas - Sistem Deteksi Kembar",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Daftar Stop Words Bahasa Indonesia
INDONESIAN_STOP_WORDS = [
    'dan', 'yang', 'di', 'ke', 'dari', 'ini', 'itu', 'untuk', 'dengan',
    'akan', 'pada', 'adalah', 'sebagai', 'dalam', 'tidak', 'bahwa',
    'juga', 'atau', 'tersebut', 'dapat', 'telah', 'sudah', 'saya',
    'anda', 'mereka', 'kita', 'kami', 'ada', 'oleh', 'karena', 'jika',
    'maka', 'seperti', 'ketika', 'setelah', 'sebelum', 'antara',
    'bisa', 'harus', 'lebih', 'sangat', 'semua', 'beberapa', 'hanya',
    'masih', 'sedang', 'saat', 'namun', 'tetapi', 'lalu', 'kemudian',
    'sehingga', 'agar', 'supaya', 'tersebut', 'yaitu', 'yakni',
    'maupun', 'melainkan', 'padahal', 'meskipun', 'walaupun',
    'pun', 'lah', 'kah', 'nya', 'para', 'bagi', 'hal', 'cara',
    'saja', 'dulu', 'pernah', 'belum', 'tanpa', 'hingga', 'sampai'
]

# Threshold kemiripan untuk flagging
SIMILARITY_THRESHOLD = 70  # Dalam persentase

# ============================================================
# FUNGSI EKSTRAKSI TEKS
# ============================================================

def extract_text_from_txt(file) -> str:
    """
    Ekstrak teks dari file .txt
    
    Args:
        file: File yang diupload (UploadedFile dari Streamlit)
    
    Returns:
        String berisi konten teks
    """
    try:
        # Coba decode dengan UTF-8, fallback ke latin-1
        content = file.read()
        try:
            return content.decode('utf-8')
        except UnicodeDecodeError:
            return content.decode('latin-1')
    except Exception as e:
        st.warning(f"⚠️ Gagal membaca file {file.name}: {str(e)}")
        return ""


def extract_text_from_docx(file) -> str:
    """
    Ekstrak teks dari file .docx (Word Document)
    
    Args:
        file: File yang diupload (UploadedFile dari Streamlit)
    
    Returns:
        String berisi konten teks dari semua paragraf
    """
    try:
        doc = Document(io.BytesIO(file.read()))
        paragraphs = [paragraph.text for paragraph in doc.paragraphs]
        return '\n'.join(paragraphs)
    except Exception as e:
        st.warning(f"⚠️ Gagal membaca file {file.name}: {str(e)}")
        return ""


def extract_text_from_pdf(file) -> str:
    """
    Ekstrak teks dari file .pdf
    
    Args:
        file: File yang diupload (UploadedFile dari Streamlit)
    
    Returns:
        String berisi konten teks dari semua halaman
    """
    try:
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(file.read()))
        text_content = []
        for page in pdf_reader.pages:
            text = page.extract_text()
            if text:
                text_content.append(text)
        return '\n'.join(text_content)
    except Exception as e:
        st.warning(f"⚠️ Gagal membaca file {file.name}: {str(e)}")
        return ""


def extract_text(file) -> str:
    """
    Ekstrak teks dari file berdasarkan ekstensinya
    
    Args:
        file: File yang diupload
    
    Returns:
        String berisi konten teks
    """
    filename = file.name.lower()
    
    if filename.endswith('.txt'):
        return extract_text_from_txt(file)
    elif filename.endswith('.docx'):
        return extract_text_from_docx(file)
    elif filename.endswith('.pdf'):
        return extract_text_from_pdf(file)
    else:
        st.warning(f"⚠️ Format file tidak didukung: {file.name}")
        return ""


def get_student_name(filename: str) -> str:
    """
    Ekstrak nama siswa dari nama file
    Menghapus ekstensi dan karakter underscore/dash
    
    Args:
        filename: Nama file (contoh: "Budi_Tugas1.docx")
    
    Returns:
        Nama siswa (contoh: "Budi Tugas1")
    """
    # Hapus ekstensi
    name = filename.rsplit('.', 1)[0]
    # Ganti underscore dan dash dengan spasi
    name = name.replace('_', ' ').replace('-', ' ')
    return name

# ============================================================
# FUNGSI PREPROCESSING TEKS
# ============================================================

def preprocess_text(text: str, remove_stopwords: bool = True) -> str:
    """
    Preprocessing teks untuk analisis kemiripan
    
    Langkah:
    1. Konversi ke lowercase
    2. Hapus tanda baca dan karakter spesial
    3. Hapus stop words Indonesia (opsional)
    4. Hapus extra whitespace
    
    Args:
        text: Teks asli
        remove_stopwords: Flag untuk menghapus stop words
    
    Returns:
        Teks yang sudah dibersihkan
    """
    # 1. Konversi ke lowercase
    text = text.lower()
    
    # 2. Hapus tanda baca dan karakter spesial (kecuali spasi)
    text = re.sub(r'[^\w\s]', ' ', text)
    
    # 3. Hapus angka
    text = re.sub(r'\d+', ' ', text)
    
    # 4. Hapus stop words Indonesia
    if remove_stopwords:
        words = text.split()
        words = [word for word in words if word not in INDONESIAN_STOP_WORDS]
        text = ' '.join(words)
    
    # 5. Hapus extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# ============================================================
# FUNGSI DETEKSI KEMIRIPAN
# ============================================================

def calculate_similarity(documents: Dict[str, str]) -> pd.DataFrame:
    """
    Hitung kemiripan antar dokumen menggunakan TF-IDF dan Cosine Similarity
    
    Args:
        documents: Dictionary {nama_siswa: teks_dokumen}
    
    Returns:
        DataFrame berisi matriks kemiripan (dalam persentase)
    """
    if len(documents) < 2:
        return pd.DataFrame()
    
    names = list(documents.keys())
    texts = list(documents.values())
    
    # TF-IDF Vectorization
    # Mengkonversi teks menjadi vektor numerik berdasarkan frekuensi kata
    # Untuk dokumen sedikit, jangan filter max_df karena bisa menghapus semua kata
    max_df_value = 1.0 if len(documents) <= 5 else 0.95
    
    vectorizer = TfidfVectorizer(
        min_df=1,               # Minimal dokumen yang mengandung kata
        max_df=max_df_value,    # Dinamis berdasarkan jumlah dokumen
        ngram_range=(1, 2)      # Unigrams dan bigrams untuk akurasi lebih baik
    )
    
    try:
        tfidf_matrix = vectorizer.fit_transform(texts)
    except ValueError as e:
        st.error(f"❌ Error dalam vektorisasi: {str(e)}")
        return pd.DataFrame()
    
    # Cosine Similarity
    # Mengukur kemiripan sudut antara vektor dokumen (0-1)
    similarity_matrix = cosine_similarity(tfidf_matrix)
    
    # Konversi ke persentase dan buat DataFrame
    similarity_df = pd.DataFrame(
        similarity_matrix * 100,  # Konversi ke persentase
        index=names,
        columns=names
    )
    
    return similarity_df


def get_suspect_pairs(similarity_df: pd.DataFrame, threshold: float = SIMILARITY_THRESHOLD) -> pd.DataFrame:
    """
    Dapatkan pasangan dokumen yang mencurigakan (similarity > threshold)
    
    Args:
        similarity_df: DataFrame matriks kemiripan
        threshold: Batas persentase kemiripan
    
    Returns:
        DataFrame berisi pasangan tersangka
    """
    suspects = []
    names = similarity_df.index.tolist()
    
    # Iterasi semua pasangan (tanpa duplikat)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            similarity = similarity_df.iloc[i, j]
            if similarity >= threshold:
                suspects.append({
                    'Siswa 1': names[i],
                    'Siswa 2': names[j],
                    'Kemiripan (%)': round(similarity, 2),
                    'Status': '🚨 Indikasi Menyontek' if similarity >= 80 else '⚠️ Perlu Dicek'
                })
    
    # Urutkan berdasarkan kemiripan tertinggi
    suspects_df = pd.DataFrame(suspects)
    if not suspects_df.empty:
        suspects_df = suspects_df.sort_values('Kemiripan (%)', ascending=False)
    
    return suspects_df

# ============================================================
# FUNGSI VISUALISASI
# ============================================================

def create_heatmap(similarity_df: pd.DataFrame) -> alt.Chart:
    """
    Buat heatmap untuk visualisasi matriks kemiripan
    
    Args:
        similarity_df: DataFrame matriks kemiripan
    
    Returns:
        Altair Chart object
    """
    # Reshape dataframe untuk Altair
    similarity_melted = similarity_df.reset_index().melt(
        id_vars='index',
        var_name='Siswa 2',
        value_name='Kemiripan'
    )
    similarity_melted.columns = ['Siswa 1', 'Siswa 2', 'Kemiripan']
    
    # Buat heatmap
    heatmap = alt.Chart(similarity_melted).mark_rect().encode(
        x=alt.X('Siswa 1:N', title='Siswa', sort=None),
        y=alt.Y('Siswa 2:N', title='Siswa', sort=None),
        color=alt.Color(
            'Kemiripan:Q',
            scale=alt.Scale(
                domain=[0, 50, 70, 100],
                range=['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c']
            ),
            title='Kemiripan (%)'
        ),
        tooltip=[
            alt.Tooltip('Siswa 1:N', title='Siswa 1'),
            alt.Tooltip('Siswa 2:N', title='Siswa 2'),
            alt.Tooltip('Kemiripan:Q', title='Kemiripan (%)', format='.1f')
        ]
    ).properties(
        title='Matriks Kemiripan Antar Tugas Siswa',
        width=600,
        height=500
    ).configure_axis(
        labelFontSize=11,
        titleFontSize=13
    ).configure_title(
        fontSize=16
    )
    
    return heatmap

# ============================================================
# FUNGSI EXPORT
# ============================================================

def convert_df_to_csv(df: pd.DataFrame, is_matrix: bool = True) -> bytes:
    """
    Konversi DataFrame ke CSV bytes dengan format yang rapi
    
    Args:
        df: DataFrame untuk diexport
        is_matrix: True jika matriks kemiripan, False jika data lain
    """
    # Untuk matriks, bulatkan angka ke 1 desimal
    if is_matrix:
        df_export = df.round(1)
    else:
        df_export = df.copy()
    
    return df_export.to_csv(index=True, encoding='utf-8-sig').encode('utf-8-sig')


def convert_df_to_excel(df: pd.DataFrame, sheet_name: str = 'Sheet1', is_matrix: bool = True) -> bytes:
    """
    Konversi DataFrame ke Excel bytes dengan formatting yang rapi
    
    Args:
        df: DataFrame untuk diexport
        sheet_name: Nama sheet
        is_matrix: True jika matriks kemiripan, False jika data lain
    """
    output = io.BytesIO()
    
    # Untuk matriks, bulatkan angka
    if is_matrix:
        df_export = df.round(1)
    else:
        df_export = df.copy()
    
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        # Buat worksheet kosong (tidak pakai to_excel untuk menghindari duplikasi)
        workbook = writer.book
        worksheet = workbook.add_worksheet(sheet_name)
        
        # Format untuk header
        header_format = workbook.add_format({
            'bold': True,
            'bg_color': '#2c3e50',
            'font_color': 'white',
            'border': 1,
            'align': 'center',
            'valign': 'vcenter',
            'text_wrap': True
        })
        
        # Format untuk index (nama siswa di kolom pertama)
        index_format = workbook.add_format({
            'bold': True,
            'bg_color': '#34495e',
            'font_color': 'white',
            'border': 1,
            'align': 'left',
            'valign': 'vcenter'
        })
        
        # Format untuk angka tinggi (>=80%)
        high_format = workbook.add_format({
            'bg_color': '#ffcccc',
            'font_color': '#c0392b',
            'bold': True,
            'border': 1,
            'align': 'center',
            'num_format': '0.0'
        })
        
        # Format untuk angka sedang (70-79%)
        medium_format = workbook.add_format({
            'bg_color': '#ffe6cc',
            'font_color': '#d35400',
            'border': 1,
            'align': 'center',
            'num_format': '0.0'
        })
        
        # Format untuk angka rendah (<70%)
        low_format = workbook.add_format({
            'bg_color': '#e8f5e9',
            'font_color': '#27ae60',
            'border': 1,
            'align': 'center',
            'num_format': '0.0'
        })
        
        # Format untuk sel biasa
        cell_format = workbook.add_format({
            'border': 1,
            'align': 'center',
            'valign': 'vcenter',
            'num_format': '0.0'
        })
        
        # Tulis judul
        title_format = workbook.add_format({
            'bold': True,
            'font_size': 14,
            'font_color': '#2c3e50'
        })
        worksheet.write(0, 0, f"DetektifTugas - {sheet_name}", title_format)
        
        # Tulis header (nama kolom)
        for col_num, column_name in enumerate(df_export.columns):
            worksheet.write(1, col_num + 1, column_name, header_format)
        
        # Tulis header index
        worksheet.write(1, 0, "Nama Siswa", header_format)
        
        # Tulis data dengan formatting
        for row_num, (idx, row) in enumerate(df_export.iterrows()):
            # Tulis index (nama siswa)
            worksheet.write(row_num + 2, 0, str(idx), index_format)
            
            # Tulis nilai dengan conditional formatting
            for col_num, value in enumerate(row):
                if is_matrix and isinstance(value, (int, float)):
                    if value >= 80:
                        fmt = high_format
                    elif value >= 70:
                        fmt = medium_format
                    elif value >= 50:
                        fmt = cell_format
                    else:
                        fmt = low_format
                    worksheet.write(row_num + 2, col_num + 1, value, fmt)
                else:
                    worksheet.write(row_num + 2, col_num + 1, value, cell_format)
        
        # Auto-fit column widths
        # Kolom pertama (nama)
        max_len = max(len(str(idx)) for idx in df_export.index)
        worksheet.set_column(0, 0, min(max_len + 2, 30))
        
        # Kolom data
        for col_num, column_name in enumerate(df_export.columns):
            max_len = max(
                len(str(column_name)),
                df_export[column_name].astype(str).str.len().max() if len(df_export) > 0 else 0
            )
            worksheet.set_column(col_num + 1, col_num + 1, min(max_len + 2, 25))
        
        # Set row height untuk header
        worksheet.set_row(1, 25)
        
        # Freeze panes (header tetap terlihat saat scroll)
        worksheet.freeze_panes(2, 1)
    
    return output.getvalue()


def convert_suspects_to_excel(df: pd.DataFrame) -> bytes:
    """
    Konversi DataFrame tersangka ke Excel dengan formatting khusus
    """
    output = io.BytesIO()
    
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        df.to_excel(writer, sheet_name='Daftar Tersangka', index=False, startrow=1)
        
        workbook = writer.book
        worksheet = writer.sheets['Daftar Tersangka']
        
        # Format untuk header
        header_format = workbook.add_format({
            'bold': True,
            'bg_color': '#e74c3c',
            'font_color': 'white',
            'border': 1,
            'align': 'center',
            'valign': 'vcenter'
        })
        
        # Format untuk sel biasa
        cell_format = workbook.add_format({
            'border': 1,
            'align': 'center',
            'valign': 'vcenter',
            'text_wrap': True
        })
        
        # Format untuk status menyontek
        danger_format = workbook.add_format({
            'bg_color': '#ffcccc',
            'font_color': '#c0392b',
            'bold': True,
            'border': 1,
            'align': 'center'
        })
        
        # Format untuk status perlu dicek
        warning_format = workbook.add_format({
            'bg_color': '#fff3cd',
            'font_color': '#856404',
            'border': 1,
            'align': 'center'
        })
        
        # Judul
        title_format = workbook.add_format({
            'bold': True,
            'font_size': 14,
            'font_color': '#e74c3c'
        })
        worksheet.write(0, 0, "DetektifTugas - Daftar Pasangan Mencurigakan", title_format)
        
        # Header
        headers = ['Siswa 1', 'Siswa 2', 'Kemiripan (%)', 'Status']
        for col_num, header in enumerate(headers):
            worksheet.write(1, col_num, header, header_format)
        
        # Data
        for row_num, (_, row) in enumerate(df.iterrows()):
            worksheet.write(row_num + 2, 0, row['Siswa 1'], cell_format)
            worksheet.write(row_num + 2, 1, row['Siswa 2'], cell_format)
            worksheet.write(row_num + 2, 2, row['Kemiripan (%)'], cell_format)
            
            # Status dengan format berbeda
            status = row['Status']
            if '🚨' in status or 'Menyontek' in status:
                worksheet.write(row_num + 2, 3, status.replace('🚨', '').strip(), danger_format)
            else:
                worksheet.write(row_num + 2, 3, status.replace('⚠️', '').strip(), warning_format)
        
        # Column widths
        worksheet.set_column(0, 0, 25)  # Siswa 1
        worksheet.set_column(1, 1, 25)  # Siswa 2
        worksheet.set_column(2, 2, 15)  # Kemiripan
        worksheet.set_column(3, 3, 20)  # Status
        
        # Row height
        worksheet.set_row(1, 25)
        
        # Freeze panes
        worksheet.freeze_panes(2, 0)
    
    return output.getvalue()


def generate_pdf_report(similarity_df: pd.DataFrame, suspects_df: pd.DataFrame) -> bytes:
    """
    Generate laporan PDF lengkap dengan matriks kemiripan dan daftar tersangka
    
    Args:
        similarity_df: DataFrame matriks kemiripan
        suspects_df: DataFrame daftar tersangka
    
    Returns:
        PDF file sebagai bytes
    """
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch, cm, mm
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from datetime import datetime
    
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=landscape(A4), 
                           leftMargin=1.5*cm, rightMargin=1.5*cm,
                           topMargin=1.5*cm, bottomMargin=1.5*cm)
    
    # Page width for calculations (A4 landscape = 29.7cm - margins)
    page_width = 29.7*cm - 3*cm
    
    elements = []
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=20,
        alignment=TA_CENTER,
        spaceAfter=10,
        textColor=colors.HexColor('#2c3e50')
    )
    
    subtitle_style = ParagraphStyle(
        'CustomSubtitle',
        parent=styles['Normal'],
        fontSize=10,
        alignment=TA_CENTER,
        spaceAfter=25,
        textColor=colors.grey
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=13,
        spaceAfter=8,
        spaceBefore=15,
        textColor=colors.HexColor('#2c3e50')
    )
    
    # Cell style for wrapping text in tables
    cell_style = ParagraphStyle(
        'CellStyle',
        parent=styles['Normal'],
        fontSize=9,
        alignment=TA_CENTER,
        leading=11
    )
    
    cell_style_left = ParagraphStyle(
        'CellStyleLeft',
        parent=styles['Normal'],
        fontSize=9,
        alignment=TA_LEFT,
        leading=11
    )
    
    header_cell_style = ParagraphStyle(
        'HeaderCellStyle',
        parent=styles['Normal'],
        fontSize=9,
        alignment=TA_CENTER,
        textColor=colors.whitesmoke,
        leading=11
    )
    
    # Title
    elements.append(Paragraph("DetektifTugas - Laporan Kemiripan", title_style))
    elements.append(Paragraph(f"Dibuat pada: {datetime.now().strftime('%d %B %Y, %H:%M WIB')}", subtitle_style))
    
    # Summary
    elements.append(Paragraph("Ringkasan Analisis", heading_style))
    summary_data = [
        [Paragraph("<b>Metrik</b>", header_cell_style), Paragraph("<b>Nilai</b>", header_cell_style)],
        [Paragraph("Total Dokumen Dianalisis", cell_style_left), Paragraph(str(len(similarity_df)), cell_style)],
        [Paragraph("Jumlah Pasangan Tersangka", cell_style_left), Paragraph(str(len(suspects_df)), cell_style)],
        [Paragraph("Kemiripan Tertinggi", cell_style_left), 
         Paragraph(f"{suspects_df['Kemiripan (%)'].max():.1f}%" if not suspects_df.empty else "-", cell_style)]
    ]
    summary_table = Table(summary_data, colWidths=[5*cm, 3*cm])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f8f9fa')),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#dee2e6')),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
    ]))
    elements.append(summary_table)
    elements.append(Spacer(1, 15))
    
    # Suspect List
    if not suspects_df.empty:
        elements.append(Paragraph("Daftar Pasangan Mencurigakan", heading_style))
        
        # Calculate column widths based on page width
        col_widths = [6*cm, 6*cm, 2.5*cm, 4*cm]
        
        # Prepare data with header using Paragraph for text wrapping
        suspect_data = [[
            Paragraph("<b>Siswa 1</b>", header_cell_style),
            Paragraph("<b>Siswa 2</b>", header_cell_style), 
            Paragraph("<b>Kemiripan</b>", header_cell_style), 
            Paragraph("<b>Status</b>", header_cell_style)
        ]]
        
        for _, row in suspects_df.iterrows():
            status_text = "Indikasi Menyontek" if row['Kemiripan (%)'] >= 80 else "Perlu Dicek"
            suspect_data.append([
                Paragraph(str(row['Siswa 1']), cell_style),
                Paragraph(str(row['Siswa 2']), cell_style),
                Paragraph(f"{row['Kemiripan (%)']:.1f}%", cell_style),
                Paragraph(status_text, cell_style)
            ])
        
        suspect_table = Table(suspect_data, colWidths=col_widths)
        suspect_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e74c3c')),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#fdf2f2')),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#dee2e6')),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('LEFTPADDING', (0, 0), (-1, -1), 5),
            ('RIGHTPADDING', (0, 0), (-1, -1), 5),
        ]))
        elements.append(suspect_table)
    else:
        elements.append(Paragraph("Tidak ditemukan pasangan mencurigakan!", 
                                  ParagraphStyle('Success', fontSize=11, textColor=colors.HexColor('#27ae60'))))
    
    elements.append(Spacer(1, 15))
    
    # Similarity Matrix
    elements.append(Paragraph("Matriks Kemiripan (%)", heading_style))
    
    # Limit matrix size for PDF readability - max 8 for better fit
    max_display = min(8, len(similarity_df))
    display_df = similarity_df.iloc[:max_display, :max_display]
    
    # Style for matrix cells with text wrapping (smaller font for long names)
    matrix_header_style = ParagraphStyle(
        'MatrixHeader',
        parent=styles['Normal'],
        fontSize=7,
        alignment=TA_CENTER,
        textColor=colors.whitesmoke,
        leading=9,
        wordWrap='CJK'
    )
    
    matrix_row_header_style = ParagraphStyle(
        'MatrixRowHeader',
        parent=styles['Normal'],
        fontSize=7,
        alignment=TA_LEFT,
        textColor=colors.whitesmoke,
        leading=9,
        wordWrap='CJK'
    )
    
    # Calculate dynamic column width - wider first column for names
    first_col_width = 4.5*cm
    remaining_width = page_width - first_col_width - 1*cm
    data_col_width = remaining_width / max_display
    
    # Prepare matrix data with full names (text wrapping)
    header_row = [Paragraph("", matrix_header_style)]
    for col in display_df.columns[:max_display]:
        header_row.append(Paragraph(f"<b>{str(col)}</b>", matrix_header_style))
    
    matrix_data = [header_row]
    
    for idx, row in display_df.iterrows():
        row_data = [Paragraph(f"<b>{str(idx)}</b>", matrix_row_header_style)]
        for val in row.values[:max_display]:
            # Color code the values
            val_int = int(val)
            if val_int >= 80:
                color = '#e74c3c'  # Red
            elif val_int >= 70:
                color = '#e67e22'  # Orange
            elif val_int >= 50:
                color = '#f39c12'  # Yellow
            else:
                color = '#27ae60'  # Green
            row_data.append(Paragraph(f"<font color='{color}'><b>{val_int}</b></font>", cell_style))
        matrix_data.append(row_data)
    
    col_widths_matrix = [first_col_width] + [data_col_width] * max_display
    matrix_table = Table(matrix_data, colWidths=col_widths_matrix)
    matrix_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2c3e50')),
        ('BACKGROUND', (0, 1), (0, -1), colors.HexColor('#2c3e50')),
        ('BACKGROUND', (1, 1), (-1, -1), colors.HexColor('#f8f9fa')),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#dee2e6')),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 4),
        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
    ]))
    elements.append(matrix_table)
    
    if len(similarity_df) > max_display:
        elements.append(Spacer(1, 8))
        elements.append(Paragraph(
            f"* Menampilkan {max_display} dari {len(similarity_df)} siswa. Download Excel untuk data lengkap.", 
            ParagraphStyle('Note', fontSize=8, textColor=colors.grey, alignment=TA_LEFT)
        ))
    
    # Color Legend
    elements.append(Spacer(1, 15))
    elements.append(Paragraph("Keterangan Warna:", ParagraphStyle('LegendTitle', fontSize=9, textColor=colors.grey)))
    legend_text = "Hijau (0-49%): Aman | Kuning (50-69%): Sedang | Oranye (70-79%): Perlu Dicek | Merah (80-100%): Indikasi Menyontek"
    elements.append(Paragraph(legend_text, ParagraphStyle('Legend', fontSize=8, textColor=colors.grey)))
    
    # Footer
    elements.append(Spacer(1, 25))
    elements.append(Paragraph(
        "Dibuat dengan DetektifTugas - Sistem Deteksi Kembar untuk Guru Indonesia", 
        ParagraphStyle('Footer', fontSize=9, alignment=TA_CENTER, textColor=colors.HexColor('#95a5a6'))
    ))
    
    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()

# ============================================================
# MAIN APPLICATION
# ============================================================

def main():
    """Fungsi utama aplikasi DetektifTugas"""
    
    # ---- HEADER ----
    st.title("🔍 DetektifTugas")
    st.markdown("### Sistem Deteksi Kembar (Plagiarism Checker)")
    st.markdown("""
    Aplikasi ini membantu guru untuk mendeteksi kemiripan tugas antar siswa.
    Upload tugas dalam format `.txt`, `.docx`, atau `.pdf`, lalu klik **Cek Kemiripan**.
    """)
    
    st.divider()
    
    # ---- SIDEBAR ----
    with st.sidebar:
        st.header("⚙️ Pengaturan")
        
        # Threshold setting
        threshold = st.slider(
            "Batas Kemiripan (%)",
            min_value=50,
            max_value=95,
            value=SIMILARITY_THRESHOLD,
            step=5,
            help="Pasangan dengan kemiripan di atas batas ini akan ditandai sebagai tersangka"
        )
        
        # Stop words toggle
        remove_stopwords = st.checkbox(
            "Hapus Stop Words Indonesia",
            value=True,
            help="Menghapus kata-kata umum seperti 'dan', 'yang', 'di' untuk akurasi lebih baik"
        )
        
        st.divider()
        
        st.markdown("### 📖 Panduan")
        st.markdown("""
        1. Upload file tugas siswa (max 50 file)
        2. Nama file = Nama siswa
        3. Klik tombol **Cek Kemiripan**
        4. Lihat hasil di dashboard
        5. Download laporan jika perlu
        """)
        
        st.divider()
        
        st.markdown("### 🎨 Legenda Warna")
        st.markdown("""
        - 🟢 **Hijau**: Kemiripan rendah (0-50%)
        - 🟡 **Kuning**: Kemiripan sedang (50-70%)
        - 🟠 **Oranye**: Kemiripan tinggi (70-80%)
        - 🔴 **Merah**: Sangat mirip (80-100%)
        """)
    
    # ---- FILE UPLOAD ----
    st.header("📤 Unggah Tugas Siswa")
    
    uploaded_files = st.file_uploader(
        "Pilih file tugas (maksimal 50 file)",
        type=['txt', 'docx', 'pdf'],
        accept_multiple_files=True,
        help="Format yang didukung: .txt, .docx, .pdf"
    )
    
    # Validasi jumlah file
    if len(uploaded_files) > 50:
        st.error("❌ Maksimal 50 file yang dapat diupload sekaligus!")
        return
    
    if uploaded_files:
        st.success(f"✅ {len(uploaded_files)} file berhasil diupload")
        
        # Tampilkan daftar file
        with st.expander("📋 Lihat Daftar File", expanded=False):
            for i, file in enumerate(uploaded_files, 1):
                st.write(f"{i}. {file.name} ({file.size / 1024:.1f} KB)")
    
    st.divider()
    
    # ---- ANALYSIS BUTTON ----
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        analyze_button = st.button(
            "🔎 Cek Kemiripan",
            type="primary",
            use_container_width=True,
            disabled=len(uploaded_files) < 2
        )
    
    if len(uploaded_files) == 1:
        st.info("💡 Upload minimal 2 file untuk membandingkan kemiripan.")
    
    # ---- ANALYSIS PROCESS ----
    if analyze_button and len(uploaded_files) >= 2:
        
        # Progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Step 1: Ekstraksi teks
        status_text.text("📖 Membaca file...")
        documents_raw = {}
        documents_processed = {}
        
        for i, file in enumerate(uploaded_files):
            student_name = get_student_name(file.name)
            text = extract_text(file)
            
            if text.strip():
                documents_raw[student_name] = text
                documents_processed[student_name] = preprocess_text(text, remove_stopwords)
            
            progress_bar.progress((i + 1) / len(uploaded_files) * 0.5)
        
        if len(documents_processed) < 2:
            st.error("❌ Tidak cukup dokumen yang valid untuk dianalisis!")
            return
        
        # Step 2: Kalkulasi kemiripan
        status_text.text("🧮 Menghitung kemiripan...")
        similarity_df = calculate_similarity(documents_processed)
        progress_bar.progress(0.8)
        
        # Step 3: Identifikasi tersangka
        status_text.text("🔍 Mengidentifikasi kemiripan tinggi...")
        suspects_df = get_suspect_pairs(similarity_df, threshold)
        progress_bar.progress(1.0)
        
        status_text.text("✅ Analisis selesai!")
        
        # Store results in session state
        st.session_state['similarity_df'] = similarity_df
        st.session_state['suspects_df'] = suspects_df
        st.session_state['documents_raw'] = documents_raw
        st.session_state['analysis_done'] = True
    
    # ---- RESULTS DASHBOARD ----
    if st.session_state.get('analysis_done', False):
        similarity_df = st.session_state['similarity_df']
        suspects_df = st.session_state['suspects_df']
        documents_raw = st.session_state['documents_raw']
        
        st.divider()
        st.header("📊 Hasil Analisis")
        
        # Summary metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("📄 Total Dokumen", len(similarity_df))
        with col2:
            st.metric("🚨 Pasangan Tersangka", len(suspects_df))
        with col3:
            if not suspects_df.empty:
                max_sim = suspects_df['Kemiripan (%)'].max()
                st.metric("📈 Kemiripan Tertinggi", f"{max_sim:.1f}%")
            else:
                st.metric("📈 Kemiripan Tertinggi", "< threshold")
        
        # Tabs for different views
        tab1, tab2, tab3 = st.tabs([
            "🗺️ Matriks Kemiripan",
            "🚨 Daftar Tersangka",
            "📝 Perbandingan Teks"
        ])
        
        # Tab 1: Heatmap
        with tab1:
            st.subheader("Matriks Kemiripan Antar Siswa")
            
            if len(similarity_df) <= 15:
                # Untuk dataset kecil, gunakan Altair heatmap
                heatmap = create_heatmap(similarity_df)
                st.altair_chart(heatmap, use_container_width=True)
            else:
                # Untuk dataset besar, tampilkan tabel dengan styling
                st.warning("📊 Dataset terlalu besar untuk heatmap visual. Menampilkan tabel.")
            
            # Always show the data table
            st.markdown("#### 📋 Data Matriks Kemiripan")
            
            # Display the dataframe with percentage formatting
            st.dataframe(
                similarity_df.style.format("{:.1f}%"),
                use_container_width=True
            )
        
        # Tab 2: Suspect List
        with tab2:
            st.subheader("Daftar Pasangan dengan Kemiripan Tinggi")
            
            if suspects_df.empty:
                st.success(f"🎉 Tidak ada pasangan dengan kemiripan di atas {threshold}%!")
                st.balloons()
            else:
                st.warning(f"⚠️ Ditemukan {len(suspects_df)} pasangan mencurigakan!")
                
                # Display suspect table
                st.dataframe(
                    suspects_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        'Siswa 1': st.column_config.TextColumn('Siswa 1', width='medium'),
                        'Siswa 2': st.column_config.TextColumn('Siswa 2', width='medium'),
                        'Kemiripan (%)': st.column_config.ProgressColumn(
                            'Kemiripan (%)',
                            min_value=0,
                            max_value=100,
                            format='%.1f%%'
                        ),
                        'Status': st.column_config.TextColumn('Status', width='medium')
                    }
                )
        
        # Tab 3: Side-by-side comparison
        with tab3:
            st.subheader("Perbandingan Teks Side-by-Side")
            
            student_names = list(documents_raw.keys())
            
            col1, col2 = st.columns(2)
            with col1:
                student1 = st.selectbox("Pilih Siswa 1", student_names, key='student1')
            with col2:
                # Filter out student1 from options
                other_students = [s for s in student_names if s != student1]
                student2 = st.selectbox("Pilih Siswa 2", other_students, key='student2')
            
            if student1 and student2:
                # Show similarity score
                sim_score = similarity_df.loc[student1, student2]
                
                if sim_score >= 80:
                    st.error(f"🚨 Kemiripan: **{sim_score:.1f}%** - Sangat Mirip!")
                elif sim_score >= 70:
                    st.warning(f"⚠️ Kemiripan: **{sim_score:.1f}%** - Perlu Dicek")
                elif sim_score >= 50:
                    st.info(f"💡 Kemiripan: **{sim_score:.1f}%** - Sedang")
                else:
                    st.success(f"✅ Kemiripan: **{sim_score:.1f}%** - Aman")
                
                # Side by side text display
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"#### 📄 {student1}")
                    st.text_area(
                        "Teks asli",
                        documents_raw[student1],
                        height=400,
                        key='text1',
                        disabled=True
                    )
                
                with col2:
                    st.markdown(f"#### 📄 {student2}")
                    st.text_area(
                        "Teks asli",
                        documents_raw[student2],
                        height=400,
                        key='text2',
                        disabled=True
                    )
        
        # ---- DOWNLOAD SECTION ----
        st.divider()
        st.header("📥 Unduh Laporan")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            csv_data = convert_df_to_csv(similarity_df)
            st.download_button(
                label="📊 Matriks (CSV)",
                data=csv_data,
                file_name="matriks_kemiripan.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        with col2:
            excel_data = convert_df_to_excel(similarity_df, 'Matriks Kemiripan', is_matrix=True)
            st.download_button(
                label="📊 Matriks (Excel)",
                data=excel_data,
                file_name="matriks_kemiripan.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )
        
        with col3:
            if not suspects_df.empty:
                suspects_excel = convert_suspects_to_excel(suspects_df.reset_index(drop=True))
                st.download_button(
                    label="🚨 Tersangka (Excel)",
                    data=suspects_excel,
                    file_name="daftar_tersangka.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )
            else:
                st.button(
                    "🚨 Tersangka (Excel)",
                    disabled=True,
                    use_container_width=True,
                    help="Tidak ada tersangka yang ditemukan"
                )
        
        with col4:
            pdf_data = generate_pdf_report(similarity_df, suspects_df)
            st.download_button(
                label="📄 Laporan (PDF)",
                data=pdf_data,
                file_name="laporan_kemiripan.pdf",
                mime="application/pdf",
                use_container_width=True
            )
    
    # ---- FOOTER ----
    st.divider()
    st.markdown("""
    <div style='text-align: center; color: #888;'>
        <p>DetektifTugas v1.0 | Dibuat dengan ❤️ untuk Guru Indonesia</p>
        <p>Menggunakan TF-IDF & Cosine Similarity untuk deteksi kemiripan teks</p>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":
    main()
