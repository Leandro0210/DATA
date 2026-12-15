"""Record final validated scope without claiming unrecorded deliverables."""
from pathlib import Path
import json,re,sys
ROOT=Path(__file__).resolve().parents[1]
def main():
    d=ROOT/'docs';v=json.loads((d/'evidence/F11_validation.json').read_text(encoding='utf-8'));assert v['status']=='PASS';assert (ROOT/'report.pdf').read_bytes()[:5]==b'%PDF-'
    def edit(p,fn):
        s=p.read_text(encoding='utf-8');t=fn(s)
        if t!=s:p.write_text(t,encoding='utf-8',newline='\n')
    p=d/'REQUIREMENTS.md'
    def matrix(s):
        rows={
        'R05':'| R05 | §5 greedy mismos 50 tokens cuando contexto permite; near-tie diagnosticado | F08/F11 | F11: tres prompts, cuatro backends propios, 600/600 IDs y 614400 logits vs Torch; near-tie F10 preservado | PASS |',
        'R19':'| R19 | §6.4/5 experimentos, fallos, decisiones y éxitos dentro PDF | F00–F11 | report.pdf incorpora íntegra la bitácora local y análisis; no todos los experimentos históricos tienen gráfico aislado | PARTIAL |',
        'R21':'| R21 | §6.7 roofline y siete preguntas de análisis | F10/F11 | report.pdf sección 6; roofline modelado, siete preguntas, gráficas y límites | PASS |',
        'R22':'| R22 | §7 notebook Colab reproducible, Drive, hardware/versiones, CPU hilos 1/2 | F00/F11 | notebook 25 restaura 344 inputs, 15 etapas PASS; tablas de archivos históricos, notebooks 00–24 para retiming individual | PARTIAL |',
        'R23':'| R23 | §8 repo, CMake, tests, run_all_tests.sh, report.pdf, tokenizer/pesos o reproducción, demo 3 min | F11 | código, PDF, notebook, bundle y demo ejecutable validados; grabación y entrega externa pendientes de confirmación | PARTIAL |'}
        lines=[rows.get(l.split('|')[1].strip(),l) if l.startswith('| R') else l for l in s.splitlines()];s='\n'.join(lines)+'\n';s=s.replace('cierre experimental F10','cierre de reproducción F11',1);return s.split('\nF10 se cierra como hito experimental')[0].rstrip()+'\n\nF11: validación técnica aceptada (15 etapas). R10/R11/R12 siguen parciales; R19/R22 documentan la cobertura de gráficos y la diferencia entre reconstruir resultados y retimar cada experimento. R23 no se declara completo hasta verificar el video y la entrega.\n'
    edit(p,matrix)
    stamp='## F11 — Final reproduction (2026-12-15)'
    msg='\n\n'+stamp+'\n\nWindows: 3 focused tests PASS, 344/344 inputs, 28 external assets. Colab restored exact PR41 commit 21d017e: 15 stages PASS, 15 CPU and 24 CUDA CTests, 149 Python tests. Offline audit: 33/33 hashes, 600/600 greedy IDs, 614400 logits, max abs 1.4349035645011554e-5. Diagnostic demo 1/4/16 clients, 126 measured requests, 924 tokens, no failures. Reproduced 7/7 historical scenarios from evidence without retiming. report.pdf generated from full historical log and audited results. Limitations R10/R11/R12/R19/R22 remain explicit. Windows report generation initially failed with WinError 32 on a temporary Nsight SQLite file; fixed explicit connection closure using contextlib.closing. Benchmark data unchanged. No slide deck required. Video recording and external submission not yet verified. See docs/F11_VALIDATION.md.\n'
    for name in ('PROJECT_STATUS.md','HANDOFF.md','EXPERIMENT_LOG.md'):edit(d/name,lambda s:s if stamp in s else s.rstrip()+msg)
    edit(d/'F11_DELIVERY.md',lambda s:s.replace('Estado del notebook: pendiente de ejecución y aceptación Colab.','Estado del notebook: PASS, 15 etapas, verificado en Colab. Ver F11_VALIDATION.md.').replace('demo grabada, presentación y auditoría final','demo grabada y auditoría final'))
    assert '[Informe final PDF](report.pdf)' in (ROOT/'README.md').read_text(encoding='utf-8'), 'README final requerido'
    assert not (d/'DATA_Defensa.pptx').exists(), 'retirar diapositivas no exigidas'
    print('PASS: documentation recorded; video and external submission remain unverified')
if __name__=='__main__':main()
