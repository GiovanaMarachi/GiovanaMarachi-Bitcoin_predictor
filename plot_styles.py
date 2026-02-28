import matplotlib.pyplot as plt
import os

def set_pub_style():
    """Configura los estilos de Matplotlib para una apariencia profesional."""
    # Intentar cargar un estilo profesional, con fallback si no existe
    try:
        if 'seaborn-v0_8-paper' in plt.style.available:
            plt.style.use('seaborn-v0_8-paper')
        elif 'seaborn-paper' in plt.style.available:
            plt.style.use('seaborn-paper')
        else:
            plt.style.use('ggplot') # Fallback seguro
    except Exception:
        pass # Mantener estilo por defecto si hay error
    
    params = {
        'figure.figsize': (12, 6),
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'grid.alpha': 0.3,
        'grid.linestyle': '--',
        'lines.linewidth': 1.5,
        'figure.dpi': 300,
        'savefig.bbox': 'tight',
        'font.family': 'serif',
        'axes.spines.top': False,
        'axes.spines.right': False,
    }
    plt.rcParams.update(params)
    print("Estilo profesional configurado.")

def save_plot(filename_base, run_dir):
    """Guarda el gráfico actual en formatos PNG, PDF y SVG."""
    formats = ['png', 'pdf', 'svg']
    for fmt in formats:
        path = os.path.join(run_dir, f"{filename_base}.{fmt}")
        plt.savefig(path, format=fmt, dpi=300)
        if fmt == 'png':
            print(f" Gráfico guardado: {path}")

def get_colors():
    """Devuelve una paleta de colores profesional."""
    return {
        'real': '#1f77b4',      # Azul elegante
        'pred': '#ff7f0e',      # Naranja vibrante
        'train_loss': '#2ca02c', # Verde
        'val_loss': '#d62728'    # Rojo
    }
