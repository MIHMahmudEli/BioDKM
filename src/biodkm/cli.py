"""Thin explicit command dispatch; importing this module does not execute work."""
import argparse,json

def main(argv=None):
    parser=argparse.ArgumentParser(description='BioDKM evidence inspection and isolated manuscript builds')
    parser.add_argument('--root',help='Path to the evidence checkout')
    commands=parser.add_subparsers(dest='command',required=True)
    commands.add_parser('verify-primary',help='Check saved primary topic weights and coherence means; no model fitting')
    figure=commands.add_parser('figure-plan',help='List verified frozen producers and inputs; does not execute them')
    figure.add_argument('--figure',type=int)
    build=commands.add_parser('build-manuscript',help='Compile twice in an isolated directory')
    build.add_argument('--output-dir',required=True)
    hashes=commands.add_parser('verify-hashes',help='Verify every file in a path/sha256 CSV manifest')
    hashes.add_argument('--manifest',required=True)
    commands.add_parser('test',help='Run repository regression tests using the installed package')
    mesh=commands.add_parser('reproduce-mesh',help='Reproduce fixed MeSH decisions from saved official source')
    mesh.add_argument('--output-dir',required=True)
    meshfig=commands.add_parser('mesh-figures',help='Render corrected Figure 7 to a separate directory')
    meshfig.add_argument('--output-dir',required=True)
    umapfig=commands.add_parser('umap-figures',help='Render the fifteen 600-ppi Figure 4 UMAP PNG panels to a separate directory')
    umapfig.add_argument('--output-dir',required=True)
    resource=commands.add_parser('prepare-text',help='Explicitly download and verify the pinned NLTK stop-word resource')
    resource.add_argument('--output-dir',required=True)
    args=parser.parse_args(argv)
    from . import workflows
    if args.command=='verify-primary':result=workflows.verify_primary(args.root)
    elif args.command=='figure-plan':result=workflows.figure_plan(args.root,args.figure)
    elif args.command=='build-manuscript':result=workflows.build_manuscript(args.root,args.output_dir)
    elif args.command=='verify-hashes':result=workflows.verify_hashes(args.root,args.manifest)
    elif args.command=='test':return workflows.run_tests(args.root)
    elif args.command=='prepare-text':result=workflows.prepare_text(args.root,args.output_dir)
    else:
        from .config import repository_root
        from pathlib import Path
        root=repository_root(args.root);out=Path(args.output_dir).resolve()
        if out.is_relative_to(root):raise ValueError('Reproduction output must be outside the evidence checkout')
        if args.command=='reproduce-mesh':
            from .mesh_audit import reconcile
            reconcile(root,root/'docs/audits/step10e_mesh',output_dir=out)
        elif args.command=='umap-figures':
            from .umap_figures import generate
            from .preprocessing import english_stopwords
            result={'output_dir':str(out),'command':args.command,'panels':generate(root,output_dir=out,stop_words=english_stopwords())}
            print(json.dumps(result,indent=2))
            return 0
        else:
            from .mesh_figures import generate
            generate(root,output_dir=out)
        result={'output_dir':str(out),'command':args.command}
    print(json.dumps(result,indent=2))
    return 0
