"""
Modos dipolares e indices de girificacao direcionais
===================================================

Bruno Mota -- metaBIO lab, Instituto de Fisica / UFRJ


O QUE ESTE PROGRAMA FAZ
-----------------------
Dada uma superficie fechada (tipicamente um cortex, em .stl ou .ply), ele:

1. Calcula os autovalores e autofuncoes mais baixos do operador de
   Laplace-Beltrami da malha.

2. Identifica entre eles tres modos *dipolares* -- campos com um unico maximo
   e um unico minimo sobre a superficie, orientados segundo os tres eixos
   anatomicos. Os dois primeiros modos nao triviais em geral ja sao dipolares.
   O terceiro normalmente nao e, e por isso e construido como uma combinacao

       phi(theta) = cos(theta) * e3 + sin(theta) * e4,

   varrendo theta em [0, pi) e ficando com o intervalo angular ("arco") em que
   a combinacao passa no teste de dipolaridade. Dentro desse arco, o angulo
   escolhido e o ponto medio (padrao) ou o que maximiza o gap espectral da
   covariancia do gradiente (opcao --spectral-gap). O ponto medio e o centro
   do arco, a meio caminho entre as suas duas extremidades, cada uma
   localizada por bissecao a partir da grade de 0,5 grau. Assim o resultado
   nao depende do sinal, que e arbitrario, de e3 e de e4.

3. Repete os passos 1 e 2 para o fecho convexo (convex hull) da mesma
   superficie. O fecho devolvido pelo qhull herda so os vertices da casca
   externa, e por isso vem com triangulos muito alongados; antes de calcular o
   espectro ele passa por uma remalhagem isotropica do MeshLab, com comprimento
   de aresta alvo igual ao da superficie original. A area usada como Ae continua
   sendo a do fecho exato, e nao a da versao remalhada.

4. Compara os dois. O indice de girificacao direcional na direcao i e

       g_i = comprimento de onda do modo i na superficie
             ---------------------------------------------
             comprimento de onda do modo i no fecho convexo

   Aqui o comprimento de onda de um modo de autovalor lambda e tomado como
   2*pi*sqrt(2/lambda) -- numa esfera de raio R o modo dipolar tem
   lambda = 2/R^2, e essa expressao devolve 2*pi*R, a circunferencia: uma
   oscilacao completa do modo da uma volta num circulo maximo. Como g_i e uma
   razao, a constante se cancela e a escolha de convencao nao afeta o
   resultado. Na figura, a barra verde de cada modo tem o comprimento de onda
   dividido por pi, 2*sqrt(2/lambda): na esfera, o diametro.


COMO USAR
---------
    python spectralmesh_dipolar_modes.py malha.stl
    python spectralmesh_dipolar_modes.py malha.stl --no-visualize
    python spectralmesh_dipolar_modes.py                 # lote

Sem argumento, processa todos os .stl, .ply e .obj da pasta _Input_Meshes.

    --no-visualize   nao abre a janela interativa do PyVista. Use em lote, ou
                     em maquina sem tela.
    --spectral-gap   escolhe o terceiro modo pelo criterio do gap espectral
                     (Criterio 3) em vez do ponto medio do arco (Criterio 1,
                     que e o padrao).
    --verbose        mostra o progresso das varreduras angulares, que sao a
                     parte lenta em malhas grandes.


O QUE SAI
---------
Uma pasta com o nome da malha, contendo:

    <malha>.<ext>               copia da malha de entrada. Se a entrada for
                                trocada por outra malha de mesmo nome, a copia
                                e substituida.

    <malha>_dipolar.csv         os modos dipolares da *superficie*. A primeira
                                linha traz os autovalores; cada linha seguinte
                                e um vertice, com o valor do campo em cada modo.
                                O sinal de cada modo e escolhido de forma que a
                                maior componente do eixo do seu dipolo seja
                                positiva.

    <malha>_gyrification.csv    uma linha por direcao, comparando superficie e
                                fecho convexo.


COMO LER O ARQUIVO DE GIRIFICACAO
---------------------------------
As colunas sao:

    direction                indice do modo dipolar (1, 2, 3).
    lambda_surface           autovalor do modo na superficie.
    lambda_hull              autovalor do modo correspondente no fecho convexo.
    wavelength_surface       2*pi*sqrt(2/lambda) para a superficie.
    wavelength_hull          idem para o fecho convexo.
    g_dir                    o indice direcional, wavelength_surface dividido
                             por wavelength_hull.
    axis_alignment           |cos| do angulo entre o eixo do dipolo do modo na
                             superficie e o do modo no fecho convexo. Os modos
                             sao pareados pela ordem em que aparecem, e nao
                             pelo eixo; este numero e a verificacao de que o
                             pareamento faz sentido. Perto de 1 esta certo;
                             longe de 1 quer dizer que as duas superficies
                             ordenaram os eixos de maneira diferente e as
                             linhas precisam ser trocadas na mao.
    axis_surface_x/y/z       eixo do dipolo do modo na superficie, normalizado.
                             Aponta do lobo negativo para o positivo; pela
                             convencao de sinal acima, sua maior componente e
                             positiva.
    axis_hull_x/y/z          idem no fecho convexo.
    area_surface             area total da superficie, At.
    area_hull                area do fecho convexo, Ae.
    g_global                 At / Ae, o indice de girificacao usual.
    g_dir_product            g_1 * g_2 * g_3.
    g_global_pow_1p5         g_global elevado a 3/2, para comparar com o
                             produto dos tres indices direcionais.

As cinco ultimas colunas sao resumos da malha inteira e por isso se repetem
identicas nas tres linhas.

ONDE ESTA O CODIGO
------------------
Este arquivo e o programa de linha de comando. As funcoes que ele chama estao
no pacote meshtools, na mesma pasta: dipolar (teste de dipolaridade e os tres
modos dipolares), gyrification (fecho convexo e indices direcionais), files
(pastas, leitura da malha, tabelas) e visualization (figura do PyVista).

Vem de spectralmesh_dipolar_modes_v2_19.py, guardado em legacy/. A versao 1.0
do pacote reproduz aquele codigo; o que mudou desde entao esta listado em
README.md.

"""

import argparse
import sys
from pathlib import Path

import numpy as np

from meshtools import dipolar, files, gyrification, visualization

n_modes_default = dipolar.n_modes_default      # 4: the modes e1 ... e4

# Result folders are created next to this script.
OUTPUT_ROOT = Path(__file__).resolve().parent

# Folder processed when no mesh is given on the command line.
INPUT_FOLDER = "_Input_Meshes"


def process_mesh(mesh_file: str,
                 n_modes: int = n_modes_default,
                 visualize: bool = True,
                 use_spectral_gap: bool = False,
                 verbose: bool = False):
    """
    One mesh, start to finish: copy it into its result folder, find the
    dipolar modes of the surface and of its convex hull, write the two tables,
    optionally show the figure.
    """
    mesh_path = Path(mesh_file).resolve()
    out_dir   = files.prepare_output_folder(mesh_path, OUTPUT_ROOT)
    dest_mesh = files.copy_mesh_to_folder(mesh_path, out_dir)

    print(f"Processing: {dest_mesh.name}")

    mesh  = files.load_largest_component(dest_mesh)
    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)

    # Convex hull of the loaded surface. It gets exactly the same treatment as
    # the surface itself, and supplies the denominator of every g_i. Its qhull
    # triangulation is remeshed first (see remesh_regular); areas are taken from
    # the exact hull, the spectrum from the remeshed one.
    hull_mesh, hull_remesh, target_edge = gyrification.convex_hull_remeshed(mesh)
    hverts = np.asarray(hull_remesh.vertices)
    hfaces = np.asarray(hull_remesh.faces)

    print(f"Surface:     {len(verts):7d} vertices, {len(faces):7d} faces, "
          f"area {mesh.area:.6g}")
    print(f"Convex hull: {len(hull_mesh.vertices):7d} vertices, "
          f"{len(hull_mesh.faces):7d} faces, area {hull_mesh.area:.6g}")
    print(f"  remeshed:  {len(hverts):7d} vertices, {len(hfaces):7d} faces, "
          f"area {hull_remesh.area:.6g}  (target edge {target_edge:.4g})")

    csv_path = out_dir / f"{mesh_path.stem}_dipolar.csv"
    gyr_path = out_dir / f"{mesh_path.stem}_gyrification.csv"

    surf = dipolar.compute_dipolar_triplet(verts, faces, n_modes=n_modes,
                                           use_spectral_gap=use_spectral_gap,
                                           verbose=verbose, label="[surface] ")
    hull = dipolar.compute_dipolar_triplet(hverts, hfaces, n_modes=n_modes,
                                           use_spectral_gap=use_spectral_gap,
                                           verbose=verbose, label="[hull]    ")

    # With no dipolar mode at all the table holds its header row and nothing else.
    print(f"Saving {len(surf['modes'])} surface dipolar mode(s) to CSV.")
    surface_modes = np.column_stack(surf['modes']) if surf['modes'] else []
    files.save_dipolar_modes_csv(csv_path, surf['eigs'], surface_modes)

    table = gyrification.directional_gyrification(surf, hull, mesh.area, hull_mesh.area)
    files.save_gyrification_csv(gyr_path, table)

    if visualize:
        visualization.show_dipolar_triplet(verts, faces, surf)


def batch_process_meshes(folder, n_modes=n_modes_default, visualize=True,
                         use_spectral_gap=False, verbose: bool = False):
    """Process every mesh in `folder` (see meshtools.files.list_mesh_files)."""
    for mesh_file in files.list_mesh_files(folder):
        print(f"\n--- Processing {mesh_file.name} ---")
        process_mesh(str(mesh_file), n_modes=n_modes, visualize=visualize,
                     use_spectral_gap=use_spectral_gap, verbose=verbose)


def main():
    parser = argparse.ArgumentParser(
        description="Compute & visualize dipolar LB modes"
    )
    parser.add_argument(
        "mesh",
        nargs="?",
        help="Path to mesh file (.stl, .ply, .obj, etc.)"
    )
    parser.add_argument(
        "--no-visualize",
        action="store_true",
        help="Suppress the interactive PyVista window"
    )
    parser.add_argument(
        "--spectral-gap",
        action="store_true",
        help=(
            "Select the third dipolar quasi-mode by maximising the gradient-"
            "covariance spectral gap (Criterion 3) instead of the arc "
            "midpoint (Criterion 1, default)."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable progress reporting during arc scans and spectral-gap selection."
    )

    args = parser.parse_args()
    visualize        = not args.no_visualize
    use_spectral_gap = args.spectral_gap
    verbose          = args.verbose

    auto_verbose = verbose or sys.stdout.isatty()

    if args.mesh:
        process_mesh(args.mesh, visualize=visualize,
                     use_spectral_gap=use_spectral_gap, verbose=auto_verbose)
    else:
        batch_process_meshes(
            INPUT_FOLDER,
            visualize=visualize,
            use_spectral_gap=use_spectral_gap,
            verbose=auto_verbose,
        )


if __name__ == "__main__":
    main()
