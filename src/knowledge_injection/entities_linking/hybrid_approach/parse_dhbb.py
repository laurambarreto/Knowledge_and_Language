import os
import json
import glob
import yaml

def extract_dhbb_corpus(dhbb_text_dir="dhbb/text", output_json="dhbb_corpus.json"):
    """Extrai descrições dos ficheiros Markdown/texto do DHBB e guarda-os num dicionário JSON."""
    # Dicionário onde serão armazenados os pares {título_da_entidade: texto_biográfico}
    corpus = {}
    
    # Vai buscar todos os ficheiros .md ou .txt dentro da pasta text
    files = glob.glob(os.path.join(dhbb_text_dir, "*.*"))
    print(f"Encontrados {len(files)} ficheiros. A processar...")
    
    # Percorre cada ficheiro encontrado no diretório de texto do DHBB
    for filepath in files:
        try:
            # Abre o ficheiro em UTF-8 para preservar acentuação e caracteres especiais do português
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
                
            # O ficheiro começa com '---', tem o YAML, e fecha com outro '---'
            parts = content.split('---')
            # Garante que o ficheiro possui cabeçalho YAML delimitado e corpo de texto subsequente
            if len(parts) >= 3:
                yaml_metadata = parts[1]
                # Reúne o restante conteúdo caso existam outros separadores '---' no meio do texto
                text_content = '---'.join(parts[2:]).strip()
                
                # Ler os metadados
                metadata = yaml.safe_load(yaml_metadata)
                
                # Tentar obter o título/identificador da entidade (verifica 'title' e faz fallback para 'name')
                title = metadata.get('title', '')
                if not title and 'name' in metadata:
                    title = metadata['name']
                    
                # Adiciona ao corpus apenas se um identificador válido tiver sido encontrado
                if title:
                    # Guardamos apenas os primeiros 1000 caracteres para não sobrecarregar a memória
                    corpus[title] = text_content[:1000] 
        except Exception as e:
            continue # Ignora ficheiros com erro
            
    # Exporta o dicionário final para JSON legível (sem escapar caracteres Unicode)
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(corpus, f, ensure_ascii=False, indent=2)
        
    print(f"Sucesso! {len(corpus)} entidades extraídas para {output_json}")

if __name__ == "__main__":
    # Executa a extração utilizando os caminhos padrão de entrada e saída
    extract_dhbb_corpus()