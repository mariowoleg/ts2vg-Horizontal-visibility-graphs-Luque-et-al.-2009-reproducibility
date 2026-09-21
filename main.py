from ts2vg import HorizontalVG, NaturalVG
import numpy as np, matplotlib.pyplot as plt


def main():
    rng = np.random.default_rng(42)

    #  ---------------------------------------------------------
    # Bloque 1: Construcción de grafos sobre una serie diminuta
    #  ---------------------------------------------------------

    #ts = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] # Monótona creciente
    ts = [1.0, 5.0, 1.0, 5.0, 1.0, 5.0]# Periódica regular
    #ts = [3.0, 1.0, 4.0, 2.0, 6.0, 2.0]# Sample

    # Construimos grafos
    g_h = HorizontalVG(); g_h.build(ts)
    g_n = NaturalVG(); g_n.build(ts)

    #ts2vg devuelve las aristas como tuplas (i, j). Se pueden ordenar para comporar cómodamente
    e_h = sorted(tuple(sorted(e)) for e in g_h.edges)
    e_n = sorted(tuple(sorted(e)) for e in g_n.edges)

    print("serie: ", ts)
    print(f"HVG -> {len(e_h)} aristas: {e_h}")
    print(f"NVG -> {len(e_n)} aristas: {e_n}")
    print("solo en NVG: ", sorted(set(e_n) - set(e_h)))

    #Como todo HVG es un subset de un NVG, comprobamos:
    assert set(e_h).issubset(set(e_n))
    print("HVG subset NVG: OK")

    #  ---------------------------------------------------------
    # Bloque 2: Visualización del skyline de HVG y NVG
    #  ---------------------------------------------------------

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    for ax, (nombre, aristas) in zip(axes, [("NVG", e_n), ("HVG", e_h)]):
        ax.bar(range(len(ts)), ts, width=0.35, color="0.85", edgecolor="0.4", zorder=1)

        for(i, j) in aristas:
            if nombre == "NVG":
                #recta entre los dos tejados
                ax.plot([i, j], [ts[i], ts[j]], color="#1D9E75", lw=1.3, zorder=3)

            else:
                #linea horizontal a la altura del tejado más bajo de los dos puntos
                y = min(ts[i], ts[j])
                ax.plot([i, j], [y, y], color="#D85A30", lw=1.3, zorder=3)

        ax.scatter(range(len(ts)), ts, color="0.2", s=30, zorder=4)
        ax.set_title(f"{nombre}: {len(aristas)} aristas")
        ax.set_xlabel("indice temporal")
        ax.set_ylabel("valor")

    plt.tight_layout()
    plt.savefig("bloque2_skyline.png", dpi=150)
    ##plt.show()

    # ---------------------------------------------------------------
    # Bloque 3: distribucion de grados sobre series largas
    # ---------------------------------------------------------------

    N = 200_000
    ruido = rng.standard_normal(N)

    g = HorizontalVG(); g.build(ruido, only_degrees=True) #Con only_degree=True el grafo no dibuja aristas, sólo muestra los grados de los nodos. Más optimo
    ks, ps = g.degree_distribution #Esto devuelve dos arrays: ks[i] el grado del nodo y ps[i] la chance de que el nodo tenga grado k
    ks = np.asarray(ks); ps = np.asarray(ps)

    print("grado medio:", (ks * ps).sum()) #Esto es el grado promedio de todos los nodos del grafo, que deberia ser ~4

    # La predicción exacta de Luque et al. (2009) para series i.i.d
    k_teo = np.arange(2,26)
    p_teo = (1/3) * (2/3) ** (k_teo - 2)

    m = ps > 0
    plt.figure(figsize=(6,4))
    plt.semilogy(ks[m], ps[m], "o", ms=4, label="HVG de ruido blanco")
    plt.semilogy(k_teo, p_teo, "k-", lw=1.2, label="teoria (1/3)(2/3)^(k-2)")
    plt.xlabel("grado k"); plt.ylabel("P(k)")
    plt.xlim(1, 26); plt.legend()
    plt.savefig("bloque3_validacion.png", dpi=150)
    #plt.show()

    # ---------------------------------------------------------------
    # Bloque 4: tres dinamicas, tres huellas
    # ---------------------------------------------------------------
    N = 100_000

    # 1) PERIODICA: Un seno de periodo 17 muestras
    t = np.arange(N)
    periodica = np.sin(2 * np.pi * t / 17.0)

    # 2) ALEATORIA: la del bloque anterior
    aleatoria = rng.standard_normal(N)

    # 3) CAOTICA: mapa logistico con r = 4
    # Es DETERMINISTA (no hay ningun random aqui), pero se comporta de forma impredecible: parece ruido pero no lo es.
    caotica = np.empty(N)
    caotica[0] = 0.4

    for i in range(1, N):
        caotica[i] = 4.0 * caotica[i-1] * (1.0 - caotica[i-1])

    #Curva teorica de referencia (la de series aleatorias)
    k_teo = np.arange(2, 22)
    p_teo = (1/3) * (2/3) ** (k_teo - 2)

    fig, axes = plt.subplots(2, 3, figsize=(12,6))

    casos = [("periodica (seno)", periodica, "#7F77DD"),
         ("aleatoria",        aleatoria, "#1D9E75"),
         ("caotica (logistico)", caotica, "#D85A30")]

    for col, (nombre, x, color) in enumerate(casos):
        # fila de arriba: un trocito de la señal, para ver que pinta tiene
        axes[0, col].plot(x[:120], lw=0.9, color=color)
        axes[0, col].set_title(nombre, fontsize=10)

        #fila de abajo: P(k) del HVG frente a la teoria
        g = HorizontalVG(); g.build(x, only_degrees=True)
        ks, ps = g.degree_distribution
        ks = np.asarray(ks); ps = np.asarray(ps)
        km = (ks * ps).sum()

        m = ps > 0
        axes[1, col].semilogy(ks[m], ps[m], "o", ms=4, color=color)
        axes[1, col].semilogy(k_teo, p_teo, "k--", lw=1.0)
        axes[1, col].set_xlim(1, 22)
        axes[1, col].set_ylim(1e-6, 1)
        axes[1, col].set_xlabel("grado k")
        axes[1, col].set_title(f"<k> = {km:.3f}", fontsize=9)
        if col == 0:
            axes[1, col].set_ylabel("P(k)")

        print(f"{nombre:22s} <k> = {km:.4f}")

    plt.tight_layout()
    plt.savefig("bloque4_tres_regimenes.png", dpi=150)
    #plt.show()


    # ---------------------------------------------------------------
    # Bloque 5: cargar EEG real
    # ---------------------------------------------------------------
    import mne
    from mne.datasets import eegbci

    mne.set_log_level("ERROR")

    #subject=1, runs=[1] -> linea base con ojos abiertos.
    #La primera vez descarga el fichero y lo cachea en ~/mne_data
    fnames = eegbci.load_data(subjects=1, runs=[2], update_path=True)
    raw = mne.io.read_raw_edf(fnames[0], preload=True)

    # Los nombres de canal de este dataset vienen sucion: "Fc5.", "Af7."...
    # standardize() los deja en notacion 10-20 estandar: "FC5", "AF7"...
    eegbci.standardize(raw)
    raw.set_montage("standard_1005",on_missing="ignore")

    print(f"canales : {len(raw.ch_names)}")
    print(f"frecuencia: {raw.info['sfreq']} Hz")
    print(f"duracion: {raw.times[-1]:.1f} s")
    print(f"primeros: {raw.ch_names[:8]}")

    #---------- INCISO -----------#
    datos = raw.get_data()          # matriz (n_canales, n_muestras), en VOLTIOS
    fs = raw.info["sfreq"]
    t = np.arange(datos.shape[1]) / fs

    canales = ["Fz", "Cz", "Pz", "O1"]
    idx = [raw.ch_names.index(c) for c in canales]

    fig, axes = plt.subplots(len(idx), 1, figsize=(11, 6), sharex=True)
    for ax, i, nombre in zip(axes, idx, canales):
        # x1e6 para pasar de voltios a microvoltios, que es como se lee el EEG
        ax.plot(t[:1600], datos[i, :1600] * 1e6, lw=0.7)
        ax.set_ylabel(f"{nombre}\n(uV)")
    axes[-1].set_xlabel("tiempo (s)")
    plt.tight_layout()
    plt.savefig("bloque5_eeg_crudo.png", dpi=150)
    #plt.show()


    # ---------------------------------------------------------------
    # Bloque 5b: preprocesado minimo y ventaneo
    # ---------------------------------------------------------------

    CANALES = ["Fz", "Cz", "Pz", "O1"]
    L_FREQ, H_FREQ = 1.0, 45.0 # banda de trabajo
    DUR_VENTANA = 4.0 # segundos

    raw_f = raw.copy().pick(CANALES)
    raw_f.filter(L_FREQ, H_FREQ)

    # comparar antes / despues del filtro en un canal
    fig, axes = plt.subplots(2, 1, figsize=(11, 4.5), sharex=True)
    i = CANALES.index("Fz")
    axes[0].plot(t[:1600], raw.copy().pick(CANALES).get_data()[i, :1600]*1e6, lw=0.7)
    axes[0].set_ylabel("Fz crudo\n(uV)")
    axes[1].plot(t[:1600], raw_f.get_data()[i, :1600]*1e6, lw=0.7, color="#D85A30")
    axes[1].set_ylabel("Fz filtrado\n(uV)")
    axes[1].set_xlabel("tiempo (s)")
    plt.tight_layout(); plt.savefig("bloque5b_filtro.png", dpi=150); #plt.show()

    # --- ventaneo ---
    fs = raw_f.info["sfreq"]
    datos = raw_f.get_data()
    n_win = int(DUR_VENTANA * fs)

    ventanas = [datos[:, ini:ini+n_win] for ini in range(0, datos.shape[1] - n_win + 1, n_win)]
    X = np.stack(ventanas, axis=1) # (canales, ventanas, muestras)

    print(f"ventana = {DUR_VENTANA}s = {n_win} muestras")
    print(f"X.shape = {X.shape} (canales, ventanas, muestras)")

    # ---------------------------------------------------------------
    # Bloque 6: de ventana a vector de caracteristicas
    # ---------------------------------------------------------------
    import networkx as nx
    import pandas as pd

    def graph_features(x, kind="hvg"):
        """Convierte una ventana de señal en un diccionario de medidas de red."""
        x = np.asarray(x, dtype=float)

        # 1) El grafo, para las metricas que necesitan la estructura completa
        g = HorizontalVG() if kind == "hvg" else NaturalVG()
        g.build(x)

        G = g.as_networkx()
        grados = np.array([d for _, d in G.degree()], dtype=float)

        # 2) P(k) aparte con only_degrees=True (mucho más rapido)
        g2 = HorizontalVG() if kind == "hvg" else NaturalVG()
        g2.build(x, only_degrees=True)
        ks, ps = g2.degree_distribution
        ks = np.asarray(ks); ps = np.asarray(ps)

        # lambda: pendiente del decaimiento exponencial en semilog.
            # El rango de ajuste debe ser FIJO (k de 2 a 10) y el umbral debe ir
            # sobre el NUMERO DE NODOS (ps*N), no sobre la proporcion. Con un
            # umbral sobre ps el rango efectivo cambia con N y sesga la
            # comparacion entre ventanas de distinta longitud.
            # Validado: con este criterio el ruido blanco da 0.407-0.410 para
            # cualquier N (teorico ln(3/2) = 0.4055).
        K_MIN, K_MAX, MIN_NODOS = 2, 10, 5
        m = (ks >= K_MIN) & (ks <= K_MAX) & (ps * N >= MIN_NODOS)
        if m.sum() >= 3:
            lam = -np.polyfit(ks[m], np.log(ps[m]), 1)[0]
        else:
            lam = np.nan

        # entropia de Shannon de P(k): lo repartida que esta la conectividad
        p = ps[ps > 0]
        entropia = float(-(p * np.log(p)).sum())

        return {
            "grado_medio": float(grados.mean()),
            "grado_max": float(grados.max()),
            "lambda_pk": float(lam),
            "entropia_grados": entropia,
            "clustering": float(nx.average_clustering(G)),
            "asortatividad": float(nx.degree_assortativity_coefficient(G)),
        }

    f = graph_features(X[0, 0], "hvg")
    for k, v in f.items():
        print(f" {k:18s} {v: .4f}")

    # 1) lambda por canal: hay estructura espacial?
    for ic, ch in enumerate(CANALES):
        lams = [graph_features(X[ic, iw])["lambda_pk"] for iw in range(X.shape[1])]
        print(f"{ch}: lambda = {np.mean(lams):.3f} +- {np.std(lams):.3f}")

    # 2) variabilidad entre ventanas: es estable la medida?
    lams = [graph_features(X[0, iw])["lambda_pk"] for iw in range(X.shape[1])]
    print(f"\nFz, 15 ventanas: min={min(lams):.3f} max={max(lams):.3f}")

    # Cuanta variabilidad se debe a la longitud de ventana?
    for dur in [2.0, 4.0, 8.0, 16.0]:
        n_win = int(dur * fs)
        vent = [datos[0, i:i+n_win] for i in range(0, datos.shape[1]-n_win+1, n_win)]
        lams = [graph_features(v)["lambda_pk"] for v in vent]
        print(f"ventana {dur:5.1f}s ({n_win:5d} muestras, {len(vent):2d} ventanas): "
            f"lambda = {np.mean(lams):.3f} +- {np.std(lams):.3f}")





    













if __name__=="__main__":
    main()