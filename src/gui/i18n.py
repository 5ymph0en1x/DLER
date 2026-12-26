"""Texts and number formats of the interface, in French and English.

No Tk. Everything the user reads comes from here, so wording and formats are
testable without a window. Nothing in this module raises on bad input: an
unknown key or a missing argument degrades to readable text.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

NBSP = "\u00a0"            # between a number and its unit; French thousands separator

LANGUAGES: Dict[str, str] = {"fr": "Français", "en": "English"}

STRINGS = {
    "lang.auto": {"fr": "Automatique (Windows)", "en": "Automatic (Windows)"},
    # étapes
    "stage.receive": {"fr": "Recevoir", "en": "Receive"},
    "stage.verify": {"fr": "Vérifier", "en": "Verify"},
    "stage.extract": {"fr": "Extraire", "en": "Extract"},
    "stage.move": {"fr": "Déplacer", "en": "Move"},
    # phrase d'état
    "headline.preparing": {"fr": "Préparation…", "en": "Preparing…"},
    "headline.paused": {"fr": "En pause. La réception est suspendue.", "en": "Paused. Receiving is suspended."},
    "headline.receiving": {"fr": "Réception en cours.", "en": "Receiving."},
    "headline.receiving_left": {"fr": "Réception en cours, encore environ {eta}.", "en": "Receiving, about {eta} left."},
    "headline.both_extract": {"fr": "Réception et extraction en même temps.", "en": "Receiving and extracting at the same time."},
    "headline.both_move": {"fr": "Réception et copie en même temps.", "en": "Receiving and copying at the same time."},
    "headline.final_extract": {"fr": "Réception terminée, extraction en cours.", "en": "Received; extracting."},
    "headline.final_move": {"fr": "Réception terminée, copie en cours.", "en": "Received; copying."},
    "headline.verifying": {"fr": "Vérification des fichiers en cours.", "en": "Verifying the files."},
    "headline.verifying_missing_one": {"fr": "{n} article manque sur le serveur : vérification PAR2 complète en cours.",
                                       "en": "{n} article is missing on the server: running a full PAR2 check."},
    "headline.verifying_missing_many": {"fr": "{n} articles manquent sur le serveur : vérification PAR2 complète en cours.",
                                        "en": "{n} articles are missing on the server: running a full PAR2 check."},
    "headline.received": {"fr": "Réception terminée.", "en": "Received."},
    "headline.repairing_one": {"fr": "Réparation en cours : {n} bloc à reconstruire.", "en": "Repairing: {n} block to rebuild."},
    "headline.repairing_many": {"fr": "Réparation en cours : {n} blocs à reconstruire.", "en": "Repairing: {n} blocks to rebuild."},
    "headline.ready": {"fr": "Prêt dans environ {eta}.", "en": "Ready in about {eta}."},
    # ce qui fixe le rythme
    "limiter.destination": {"fr": "Le rythme final est fixé par le disque de destination ({disk}). La réception n'est pas ralentie.",
                            "en": "The overall pace is set by the destination disk ({disk}). Receiving is not slowed down."},
    "limiter.destination_only": {"fr": "Le rythme est fixé par le disque de destination ({disk}).",
                                 "en": "The pace is set by the destination disk ({disk})."},
    "limiter.scratch": {"fr": "Le disque de travail ({disk}) ne suit pas : la réception est ralentie.",
                        "en": "The working disk ({disk}) cannot keep up: receiving is slowed down."},
    "limiter.cpu": {"fr": "Le décodage occupe tout le processeur : la réception est ralentie.",
                    "en": "Decoding is using the whole processor: receiving is slowed down."},
    "limiter.network": {"fr": "Réception à la vitesse de la ligne.", "en": "Receiving at line speed."},
    # tuiles
    "tile.of": {"fr": "{done} sur {total}", "en": "{done} of {total}"},
    "tile.inline": {"fr": "au fil de l'eau", "en": "as it arrives"},
    "tile.pending": {"fr": "en attente", "en": "waiting"},
    "tile.done": {"fr": "terminé", "en": "done"},
    "tile.skipped": {"fr": "inutile ici", "en": "not needed here"},
    "tile.failed": {"fr": "échec", "en": "failed"},
    "tile.articles_checked_one": {"fr": "{n} contrôlé", "en": "{n} checked"},
    "tile.articles_checked_many": {"fr": "{n} contrôlés", "en": "{n} checked"},
    "tile.missing_one": {"fr": "{n} manquant", "en": "{n} missing"},
    "tile.missing_many": {"fr": "{n} manquants", "en": "{n} missing"},
    "tile.par2_not_needed": {"fr": "Intégrité prouvée, PAR2 inutile", "en": "Integrity proven, PAR2 not needed"},
    "tile.par2_verifying": {"fr": "Vérification PAR2", "en": "PAR2 verification"},
    "tile.par2_verified": {"fr": "PAR2 vérifié", "en": "PAR2 verified"},
    "tile.par2_repairing_one": {"fr": "Réparation : {n} bloc", "en": "Repairing: {n} block"},
    "tile.par2_repairing_many": {"fr": "Réparation : {n} blocs", "en": "Repairing: {n} blocks"},
    "tile.par2_repaired_one": {"fr": "Réparé : {n} bloc", "en": "Repaired: {n} block"},
    "tile.par2_repaired_many": {"fr": "Réparé : {n} blocs", "en": "Repaired: {n} blocks"},
    "tile.par2_impossible_one": {"fr": "Il manque {n} bloc", "en": "{n} block short"},
    "tile.par2_impossible_many": {"fr": "Il manque {n} blocs", "en": "{n} blocks short"},
    "tile.moving": {"fr": "déplacement {i}/{n}", "en": "moving {i}/{n}"},
    # échecs
    "failure.nothing_copied": {"fr": "Rien n'a été copié dans votre dossier de destination.",
                               "en": "Nothing was copied to your destination folder."},
    "failure.partial_copied": {"fr": "Des fichiers incomplets sont restés dans le dossier de destination : supprimez-les avant de réessayer.",
                               "en": "Incomplete files were left in the destination folder: delete them before retrying."},
    "failure.par2.title": {"fr": "Réparation impossible", "en": "Repair not possible"},
    "failure.par2.text": {"fr": "{missing} articles n'existent plus sur ce serveur, et les fichiers de récupération ne peuvent reconstruire que {available} blocs sur {needed}.",
                          "en": "{missing} articles no longer exist on this server, and the recovery files can rebuild only {available} of {needed} blocks."},
    "failure.par2.text_blocks": {"fr": "Il faut reconstruire {needed} blocs et les fichiers de récupération n'en fournissent que {available}.",
                                 "en": "{needed} blocks must be rebuilt and the recovery files provide only {available}."},
    "failure.par2.text_plain": {"fr": "Trop de données manquent : les fichiers de récupération ne suffisent pas à les reconstruire.",
                                "en": "Too much data is missing: the recovery files cannot rebuild it."},
    "failure.password.title": {"fr": "Mot de passe requis", "en": "Password required"},
    "failure.password.text": {"fr": "L'archive est protégée et le mot de passe fourni par le NZB est absent ou incorrect.",
                              "en": "The archive is protected and the password supplied by the NZB is missing or wrong."},
    "failure.password.consequence": {"fr": "Les fichiers téléchargés sont conservés ; rien n'a été extrait.",
                                     "en": "The downloaded files are kept; nothing was extracted."},
    "failure.disk.title": {"fr": "Disque plein", "en": "Disk full"},
    "failure.disk.text": {"fr": "Il n'y a plus assez de place sur {disk}.", "en": "There is not enough space left on {disk}."},
    "failure.disk.text_plain": {"fr": "Il n'y a plus assez de place sur le disque.", "en": "There is not enough space left on the disk."},
    "failure.disk.consequence": {"fr": "Le traitement s'est arrêté. Libérez de l'espace, puis réessayez.",
                                 "en": "Processing stopped. Free some space, then retry."},
    "failure.server.title": {"fr": "Connexion au serveur refusée", "en": "Server connection refused"},
    "failure.server.text": {"fr": "Le serveur a refusé la connexion ou les identifiants.",
                            "en": "The server refused the connection or the credentials."},
    "failure.server.consequence": {"fr": "Rien n'a été téléchargé. Vérifiez le serveur dans les Réglages.",
                                   "en": "Nothing was downloaded. Check the server in Settings."},
    "failure.extract.title": {"fr": "Extraction en échec", "en": "Extraction failed"},
    "failure.extract.text": {"fr": "L'archive est endommagée et n'a pas pu être extraite, même après vérification.",
                             "en": "The archive is damaged and could not be extracted, even after verification."},
    "failure.stopped.title": {"fr": "Arrêté", "en": "Stopped"},
    "failure.stopped.text": {"fr": "Vous avez arrêté ce téléchargement.", "en": "You stopped this download."},
    "failure.unknown.title": {"fr": "Échec", "en": "Failed"},
    "figure.articles": {"fr": "Articles reçus", "en": "Articles received"},
    "figure.blocks_needed": {"fr": "Blocs à reconstruire", "en": "Blocks to rebuild"},
    "figure.blocks_available": {"fr": "Blocs de récupération", "en": "Recovery blocks"},
    "figure.blocks_short": {"fr": "{available} · il en manque {short}", "en": "{available} · {short} short"},
    "figure.kept": {"fr": "Fichiers conservés", "en": "Files kept"},
    # ---- window ----------------------------------------------------------
    "ui.watch_active": {"fr": "Dossier surveillé actif", "en": "Watch folder active"},
    "ui.theme.light": {"fr": "Clair", "en": "Light"},
    "ui.theme.dark": {"fr": "Sombre", "en": "Dark"},
    "ui.theme.auto": {"fr": "Auto", "en": "Auto"},
    "ui.settings": {"fr": "Réglages", "en": "Settings"},
    "ui.now": {"fr": "EN COURS · {pos} SUR {n}", "en": "NOW · {pos} OF {n}"},
    "ui.now_single": {"fr": "EN COURS", "en": "NOW"},
    "ui.rate.receive": {"fr": "réception · {n} connexions", "en": "receiving · {n} connections"},
    "ui.rate.extract": {"fr": "extraction", "en": "extracting"},
    "ui.rate.move": {"fr": "copie", "en": "copying"},
    "ui.rate.idle": {"fr": "en attente", "en": "waiting"},
    "ui.chart.title": {"fr": "Débit", "en": "Throughput"},
    "ui.chart.receive": {"fr": "Réception", "en": "Receiving"},
    "ui.chart.dest": {"fr": "Écriture à destination", "en": "Written to destination"},
    "ui.chart.scale": {"fr": "échelle : {rate}", "en": "scale: {rate}"},
    "ui.chart.start": {"fr": "début", "en": "start"},
    "ui.chart.now": {"fr": "maintenant", "en": "now"},
    "ui.detail.connections": {"fr": "Connexions", "en": "Connections"},
    "ui.detail.articles": {"fr": "Articles", "en": "Articles"},
    "ui.detail.ram": {"fr": "Tampon mémoire", "en": "Memory buffer"},
    "ui.detail.scratch": {"fr": "Disque de travail {disk}", "en": "Working disk {disk}"},
    "ui.detail.dest": {"fr": "Destination {disk}", "en": "Destination {disk}"},
    "ui.detail.free": {"fr": "libres", "en": "free"},
    "ui.queue.title": {"fr": "À suivre", "en": "Up next"},
    "ui.queue.more": {"fr": "+ {n} autres", "en": "+ {n} more"},
    "ui.queue.empty": {"fr": "Rien d'autre dans la file", "en": "Nothing else queued"},
    "ui.queue.done_today_one": {"fr": "{n} terminé aujourd'hui", "en": "{n} finished today"},
    "ui.queue.done_today_many": {"fr": "{n} terminés aujourd'hui", "en": "{n} finished today"},
    "ui.btn.add": {"fr": "Ajouter un NZB", "en": "Add an NZB"},
    "ui.btn.pause": {"fr": "Pause", "en": "Pause"},
    "ui.btn.resume": {"fr": "Reprendre", "en": "Resume"},
    "ui.btn.stop": {"fr": "Arrêter", "en": "Stop"},
    "ui.btn.stop_all": {"fr": "Tout arrêter", "en": "Stop all"},
    "ui.btn.journal": {"fr": "Journal", "en": "Log"},
    "ui.btn.open_folder": {"fr": "Ouvrir le dossier", "en": "Open folder"},
    "ui.btn.retry": {"fr": "Réessayer", "en": "Retry"},
    "ui.btn.open_scratch": {"fr": "Ouvrir le dossier de travail", "en": "Open working folder"},
    "ui.btn.dismiss": {"fr": "Écarter", "en": "Dismiss"},
    "ui.btn.see_journal": {"fr": "Voir le journal", "en": "View log"},
    "ui.btn.choose": {"fr": "Choisir un fichier…", "en": "Choose a file…"},
    "ui.btn.back": {"fr": "Fermer", "en": "Close"},
    "ui.btn.back_running": {"fr": "Retour au téléchargement", "en": "Back to the download"},
    "ui.history.title": {"fr": "Historique", "en": "History"},
    "ui.idle.title": {"fr": "Déposez un fichier .nzb ici", "en": "Drop an .nzb file here"},
    "ui.idle.text1": {"fr": "Le reste se fait tout seul : réception, vérification, extraction,",
                      "en": "The rest is automatic: receiving, verifying, extracting,"},
    "ui.idle.text2": {"fr": "puis rangement dans votre dossier de destination.",
                      "en": "then filing into your destination folder."},
    "ui.idle.watch": {"fr": "Les fichiers placés dans {folder} sont pris automatiquement.",
                      "en": "Files placed in {folder} are picked up automatically."},
    "ui.idle.status": {"fr": "Aucun téléchargement en cours", "en": "No download in progress"},
    "ui.ready.title": {"fr": "Tout est prêt", "en": "Everything is ready"},
    "ui.ready.title_bad": {"fr": "À régler avant de commencer", "en": "To fix before starting"},
    "ui.ready.server": {"fr": "Serveur", "en": "Server"},
    "ui.ready.scratch": {"fr": "Dossier de travail", "en": "Working folder"},
    "ui.ready.dest": {"fr": "Destination", "en": "Destination"},
    "ui.ready.server_ok": {"fr": "Configuré · {n} connexions", "en": "Configured · {n} connections"},
    "ui.ready.server_missing": {"fr": "Aucun serveur configuré : ouvrez les Réglages", "en": "No server configured: open Settings"},
    "ui.ready.path_free": {"fr": "{path} · {size} libres", "en": "{path} · {size} free"},
    "ui.ready.path_missing": {"fr": "{path} · introuvable", "en": "{path} · not found"},
    "ui.recents": {"fr": "Récents", "en": "Recent"},
    "ui.recents.none": {"fr": "Aucun téléchargement pour l'instant", "en": "No download yet"},
    "ui.outcome.failed": {"fr": "Échec", "en": "Failed"},
    "ui.outcome.stopped": {"fr": "Arrêté", "en": "Stopped"},
    "ui.outcome.repaired": {"fr": "réparé", "en": "repaired"},
    "ui.end.done": {"fr": "TERMINÉ", "en": "DONE"},
    "ui.end.repaired": {"fr": "TERMINÉ · RÉPARÉ", "en": "DONE · REPAIRED"},
    "ui.end.summary": {"fr": "{files} fichiers, {size}, rangés dans {path}.", "en": "{files} files, {size}, filed in {path}."},
    "ui.end.summary_nofiles": {"fr": "{size}, rangés dans {path}.", "en": "{size}, filed in {path}."},
    "ui.end.caption": {"fr": "du dépôt au dossier final", "en": "from drop to final folder"},
    "ui.end.avg": {"fr": "{time} · {rate} en moyenne", "en": "{time} · {rate} on average"},
    "ui.end.par2_full": {"fr": "Contrôle PAR2 complet · {time}", "en": "Full PAR2 check · {time}"},
    "ui.end.par2_missing_one": {"fr": "{n} article manquant · PAR2 {time}", "en": "{n} article missing · PAR2 {time}"},
    "ui.end.par2_missing_many": {"fr": "{n} articles manquants · PAR2 {time}", "en": "{n} articles missing · PAR2 {time}"},
    "ui.end.gain": {"fr": "L'extraction a commencé pendant la réception : {time} gagnées.",
                    "en": "Extraction started while receiving: {time} saved."},
    "ui.fail.banner_one": {"fr": "{n} échec à voir : {name}", "en": "{n} failure to review: {name}"},
    "ui.fail.banner_many": {"fr": "{n} échecs à voir : {name}", "en": "{n} failures to review: {name}"},
    "ui.fail.see": {"fr": "Voir", "en": "View"},
    # ---- journal ---------------------------------------------------------
    "log.retry_missing": {"fr": "Impossible de réessayer : fichier NZB introuvable ({path})",
                          "en": "Cannot retry: NZB file not found ({path})"},
    "log.queued_again": {"fr": "Remis dans la file : {name}", "en": "Queued again: {name}"},
    "log.folder_missing": {"fr": "Dossier introuvable : {path}", "en": "Folder not found: {path}"},
    "log.cannot_open": {"fr": "Impossible d'ouvrir {path} : {error}", "en": "Cannot open {path}: {error}"},
    "log.no_nzb": {"fr": "Aucun fichier NZB valide dans ce qui a été déposé", "en": "No valid NZB file in what was dropped"},
    "log.queued": {"fr": "Ajouté à la file : {name}", "en": "Queued: {name}"},
    "log.kept": {"fr": "Fichiers conservés pour examen : {path}", "en": "Files kept for inspection: {path}"},
    "log.kept_dropped_one": {"fr": "{n} ancien échec supprimé pour faire de la place sur le disque de travail",
                             "en": "{n} old failure deleted to make room on the working disk"},
    "log.kept_dropped_many": {"fr": "{n} anciens échecs supprimés pour faire de la place sur le disque de travail",
                              "en": "{n} old failures deleted to make room on the working disk"},
    "log.watch_queued": {"fr": "Dossier surveillé : {name} ajouté à la file", "en": "Watch folder: {name} queued"},
    "log.api_listening": {"fr": "API d'ajout à l'écoute sur {host}:{port}", "en": "Ingest API listening on {host}:{port}"},
    "log.par2_before_move": {"fr": "Intégrité non prouvée par le transfert : vérification PAR2 avant la copie",
                             "en": "Integrity not proven by the transfer: PAR2 check before copying"},
    "log.script_running": {"fr": "Script après téléchargement en cours…", "en": "Running the post-download script…"},
    "log.script_result": {"fr": "Script : {message}", "en": "Script: {message}"},
    "log.starting": {"fr": "Début : {name}", "en": "Starting: {name}"},
    "log.stream_extract": {"fr": "Extraction pendant la réception : {name}…", "en": "Extracting while receiving: {name}…"},
    "log.stream_extracted": {"fr": "Extrait : {name} ({n} fichiers)", "en": "Extracted: {name} ({n} files)"},
    "log.stream_extract_failed": {"fr": "Extraction en échec : {name}", "en": "Extraction failed: {name}"},
    "log.received": {"fr": "Réception terminée : {size} en {time} ({rate})", "en": "Received: {size} in {time} ({rate})"},
    "log.stream_wait": {"fr": "Fin des extractions en cours…", "en": "Finishing the extractions…"},
    "log.stream_done": {"fr": "Extraction pendant la réception : {files} fichiers de {archives} archive(s)",
                        "en": "Extracted while receiving: {files} files from {archives} archive(s)"},
    "log.par2_needed": {"fr": "PAR2 : réparation nécessaire", "en": "PAR2: repair needed"},
    "log.direct_written": {"fr": "Contenu écrit à destination pendant la réception",
                           "en": "Content written to the destination while receiving"},
    "log.direct_aborted": {"fr": "Écriture directe abandonnée : extraction classique",
                           "en": "Direct write abandoned: regular extraction"},
    "log.extracted_during": {"fr": "Archive extraite pendant la réception", "en": "Archive extracted while receiving"},
    "log.all_extracted_during": {"fr": "Tout a été extrait pendant la réception", "en": "Everything was extracted while receiving"},
    "log.pp_started": {"fr": "Vérification et rangement…", "en": "Verifying and filing…"},
    "log.incomplete": {"fr": "Réception incomplète : tentative de réparation PAR2", "en": "Incomplete download: trying a PAR2 repair"},
    "log.server_refused": {"fr": "Aucun article reçu : le serveur a refusé la connexion ou les identifiants",
                           "en": "No article received: the server refused the connection or the credentials"},
    "log.error": {"fr": "Erreur : {error}", "en": "Error: {error}"},
    "log.completed_one": {"fr": "Terminé : {n} fichier{dest}", "en": "Done: {n} file{dest}"},
    "log.completed_many": {"fr": "Terminé : {n} fichiers{dest}", "en": "Done: {n} files{dest}"},
    "log.completed_repaired_one": {"fr": "Terminé après réparation : {n} fichier{dest}", "en": "Done after repair: {n} file{dest}"},
    "log.completed_repaired_many": {"fr": "Terminé après réparation : {n} fichiers{dest}", "en": "Done after repair: {n} files{dest}"},
    "log.pp_failed": {"fr": "Échec du traitement : {message}", "en": "Processing failed: {message}"},
    "log.pp_error": {"fr": "Erreur pendant le traitement : {error}", "en": "Error while processing: {error}"},
    "log.worker_limits": {
        "fr": "{workers} processus · {floor} à {cap} connexions · {decode} threads de décodage · {write} threads d’écriture",
        "en": "Processes {workers} · connections {floor}–{cap} · decoder threads {decode} · writer threads {write}"},
    "log.connected": {"fr": "Connecté à {host} ({n} connexions)", "en": "Connected to {host} ({n} connections)"},
    "log.connect_failed": {"fr": "Connexion impossible : {error}", "en": "Connection failed: {error}"},
    "log.stopped": {"fr": "Téléchargement arrêté", "en": "Download stopped"},
    # ---- boîtes de message, zone de notification ----------------------------
    "msg.no_server.title": {"fr": "Serveur non configuré", "en": "Server not configured"},
    "msg.no_server.text": {"fr": "Indiquez d'abord votre serveur Usenet dans les Réglages.",
                           "en": "Enter your Usenet server in Settings first."},
    "msg.incomplete.title": {"fr": "Téléchargement incomplet", "en": "Incomplete download"},
    "msg.incomplete.text": {"fr": "Le téléchargement est incomplet et le traitement après réception est désactivé.\n\n"
                                  "Activez-le dans les Réglages pour tenter une réparation PAR2.",
                            "en": "The download is incomplete and post-processing is disabled.\n\n"
                                  "Enable it in Settings to attempt a PAR2 repair."},
    "msg.warnings.title": {"fr": "Avertissements", "en": "Warnings"},
    "msg.quit_busy.title": {"fr": "Traitement en cours", "en": "Work in progress"},
    "msg.quit_busy.text": {"fr": "Un téléchargement ou une extraction est en cours.\n\n"
                                 "Quitter maintenant l'interrompt et ce qui est en cours sera perdu.\n\n"
                                 "Quitter quand même ?",
                           "en": "A download or an extraction is in progress.\n\n"
                                 "Quitting now interrupts it and the work in progress will be lost.\n\n"
                                 "Quit anyway?"},
    "tray.show": {"fr": "Afficher DLER", "en": "Show DLER"},
    "tray.pause": {"fr": "Pause", "en": "Pause"},
    "tray.resume": {"fr": "Reprendre", "en": "Resume"},
    "tray.quit": {"fr": "Quitter", "en": "Quit"},
    "tray.ready": {"fr": "DLER · prêt", "en": "DLER · ready"},
    "tray.receiving": {"fr": "DLER · {rate} ({percent} %)", "en": "DLER · {rate} ({percent}%)"},
    "tray.processing": {"fr": "DLER · vérification et rangement…", "en": "DLER · verifying and filing…"},
    # ---- réglages ----------------------------------------------------------
    "set.title": {"fr": "Réglages", "en": "Settings"},
    "set.close": {"fr": "Fermer", "en": "Close"},
    "set.browse": {"fr": "Parcourir…", "en": "Browse…"},
    "set.autosave": {"fr": "Enregistrement automatique", "en": "Saved automatically"},
    "set.token_required": {"fr": "Jeton requis (ASCII sans espaces)", "en": "Enter a token (ASCII, no spaces)"},
    "set.work_invalid": {"fr": "Dossier de travail invalide", "en": "Invalid working folder"},
    "log.raw_completed": {"fr": "Fichiers enregistrés dans {path}", "en": "Files saved in {path}"},
    "log.kept_protected": {"fr": "Dossier conservé par précaution", "en": "Folder preserved for safety"},
    "set.saved": {"fr": "Enregistré", "en": "Saved"},
    "set.save_failed": {"fr": "Enregistrement impossible", "en": "Could not save"},
    "set.save_error": {"fr": "Erreur d'enregistrement (voir le journal)", "en": "Save error (see the log)"},
    "set.seconds": {"fr": "secondes", "en": "seconds"},
    "set.tab.server": {"fr": "Serveur", "en": "Server"},
    "set.tab.download": {"fr": "Réception", "en": "Receiving"},
    "set.tab.perf": {"fr": "Performance", "en": "Performance"},
    "set.tab.pp": {"fr": "Traitement", "en": "Processing"},
    "set.tab.auto": {"fr": "Automatisation", "en": "Automation"},
    "set.tab.system": {"fr": "Système", "en": "System"},
    "set.server.section": {"fr": "Serveur Usenet", "en": "Usenet server"},
    "set.server.host": {"fr": "Adresse", "en": "Host"},
    "set.server.port": {"fr": "Port", "en": "Port"},
    "set.server.ssl": {"fr": "Connexion chiffrée (SSL/TLS)", "en": "Encrypted connection (SSL/TLS)"},
    "set.server.account": {"fr": "Compte", "en": "Account"},
    "set.server.user": {"fr": "Identifiant", "en": "Username"},
    "set.server.password": {"fr": "Mot de passe", "en": "Password"},
    "set.server.link": {"fr": "Liaison", "en": "Connection"},
    "set.server.connections": {"fr": "Connexions simultanées", "en": "Simultaneous connections"},
    "set.server.connections_unit": {"fr": "selon votre abonnement", "en": "as your plan allows"},
    "set.server.timeout": {"fr": "Délai d'attente", "en": "Timeout"},
    "set.dl.section": {"fr": "Dossier de travail", "en": "Working folder"},
    "set.dl.folder": {"fr": "Emplacement", "en": "Location"},
    "set.dl.folder_hint": {"fr": "DLER utilise un sous-dossier privé. Sans traitement automatique, les fichiers restent dans Completed.",
                           "en": "DLER uses a private subfolder. With processing off, files are saved in Completed."},
    "set.dl.retry_section": {"fr": "En cas d'erreur", "en": "On error"},
    "set.dl.retries": {"fr": "Nouvelles tentatives", "en": "Retries"},
    "set.dl.per_article": {"fr": "par article", "en": "per article"},
    "set.perf.section": {"fr": "Moteur de réception", "en": "Receiving engine"},
    "set.perf.intro": {"fr": "Réglages avancés : les valeurs par défaut conviennent à la plupart des machines.",
                       "en": "Advanced settings: the defaults suit most machines."},
    "set.perf.decoder": {"fr": "Fils de décodage", "en": "Decoder threads"},
    "set.perf.auto": {"fr": "0 = automatique", "en": "0 = automatic"},
    "set.perf.writer": {"fr": "Fils d'écriture", "en": "Writer threads"},
    "set.perf.recommended": {"fr": "recommandé : 8", "en": "recommended: 8"},
    "set.perf.pipeline": {"fr": "Requêtes en avance", "en": "Requests in advance"},
    "set.perf.per_connection": {"fr": "par connexion", "en": "per connection"},
    "set.perf.disk_section": {"fr": "Mémoire et disque", "en": "Memory and disk"},
    "set.perf.ram_spool": {"fr": "Assembler les fichiers en mémoire avant de les écrire sur le disque de travail",
                           "en": "Assemble files in memory before writing them to the working disk"},
    "set.perf.ram_buffer": {"fr": "Tampon mémoire", "en": "Memory buffer"},
    "set.perf.ram_auto": {"fr": "Go · 0 = automatique (un quart de la mémoire libre)",
                          "en": "GB · 0 = automatic (a quarter of the free memory)"},
    "set.perf.writethrough": {"fr": "Écriture directe, sans le cache de Windows (ancien mode d'écriture)",
                              "en": "Write-through, bypassing the Windows cache (legacy write path)"},
    "set.pp.section": {"fr": "Après la réception", "en": "After receiving"},
    "set.pp.enable": {"fr": "Vérifier, extraire et ranger automatiquement", "en": "Verify, extract and file automatically"},
    "set.pp.dest": {"fr": "Dossier de destination", "en": "Destination folder"},
    "set.pp.par2_section": {"fr": "Vérification", "en": "Verification"},
    "set.pp.verify": {"fr": "Vérifier les fichiers avec PAR2", "en": "Verify files with PAR2"},
    "set.pp.repair": {"fr": "Réparer automatiquement si nécessaire", "en": "Repair automatically when needed"},
    "set.pp.par2_threads": {"fr": "Fils de calcul PAR2", "en": "PAR2 threads"},
    "set.pp.par2_memory": {"fr": "Mémoire PAR2", "en": "PAR2 memory"},
    "set.pp.par2_memory_unit": {"fr": "Mo · 0 = automatique (selon la release et la mémoire libre)",
                                "en": "MB · 0 = automatic (from the release and the free memory)"},
    "set.pp.extract_section": {"fr": "Extraction", "en": "Extraction"},
    "set.pp.auto_extract": {"fr": "Extraire les archives (RAR, ZIP, 7z)", "en": "Extract archives (RAR, ZIP, 7z)"},
    "set.pp.cleanup": {"fr": "Supprimer les archives après extraction", "en": "Delete archives after extraction"},
    "set.auto.watch_section": {"fr": "Dossier surveillé", "en": "Watch folder"},
    "set.auto.watch_enable": {"fr": "Prendre automatiquement les fichiers .nzb déposés dans un dossier",
                              "en": "Pick up .nzb files dropped in a folder"},
    "set.auto.watch_folder": {"fr": "Dossier", "en": "Folder"},
    "set.auto.watch_interval": {"fr": "Vérifier toutes les", "en": "Check every"},
    "set.auto.watch_autostart": {"fr": "Commencer aussitôt (sinon : ajouter à la file)",
                                 "en": "Start at once (otherwise: add to the queue)"},
    "set.auto.script_section": {"fr": "Commande après téléchargement", "en": "Command after a download"},
    "set.auto.script_enable": {"fr": "Lancer une commande après chaque téléchargement",
                               "en": "Run a command after each download"},
    "set.auto.script_command": {"fr": "Commande", "en": "Command"},
    "set.auto.script_timeout": {"fr": "Durée maximale", "en": "Time limit"},
    "set.auto.script_env": {"fr": "Variables transmises : DLER_RELEASE, DLER_NZB, DLER_OUTPUT_DIR, DLER_EXTRACT_DIR, "
                                  "DLER_SUCCESS, DLER_REPAIRED, DLER_FILES_EXTRACTED, DLER_DOWNLOAD_BYTES",
                            "en": "Variables passed: DLER_RELEASE, DLER_NZB, DLER_OUTPUT_DIR, DLER_EXTRACT_DIR, "
                                  "DLER_SUCCESS, DLER_REPAIRED, DLER_FILES_EXTRACTED, DLER_DOWNLOAD_BYTES"},
    "set.auto.api_section": {"fr": "Ajout par un autre logiciel", "en": "Adding from another program"},
    "set.auto.api_enable": {"fr": "Accepter les NZB envoyés par HTTP, sur cette machine seulement (127.0.0.1)",
                            "en": "Accept NZBs pushed over HTTP, from this machine only (127.0.0.1)"},
    "set.auto.api_port": {"fr": "Port", "en": "Port"},
    "set.auto.api_token": {"fr": "Jeton d'accès", "en": "Access token"},
    "set.sys.lang_section": {"fr": "Affichage", "en": "Display"},
    "set.sys.lang": {"fr": "Langue", "en": "Language"},
    "set.sys.tray_section": {"fr": "Zone de notification", "en": "System tray"},
    "set.sys.minimize": {"fr": "Réduire dans la zone de notification au lieu de quitter",
                         "en": "Minimize to the tray instead of quitting"},
    "set.sys.start_minimized": {"fr": "Démarrer réduit dans la zone de notification", "en": "Start minimized in the tray"},
    "set.sys.startup_section": {"fr": "Démarrage de Windows", "en": "Windows startup"},
    "set.sys.start_with_windows": {"fr": "Lancer DLER à l'ouverture de session", "en": "Start DLER when you sign in"},
    "set.sys.registry": {"fr": "Inscrit dans le registre de votre compte (HKEY_CURRENT_USER) : aucun droit administrateur requis.",
                         "en": "Written to your account's registry (HKEY_CURRENT_USER): no administrator rights needed."},
}

_UNITS = {"fr": ("o", "Ko", "Mo", "Go"), "en": ("B", "KB", "MB", "GB")}
_KIB, _MIB, _GIB = 1024, 1024 ** 2, 1024 ** 3


def _finite(value) -> float:
    """A usable non-negative number: 0 for anything that is not one."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    return v if math.isfinite(v) and v > 0 else 0.0


def round_eta(seconds: float) -> int:
    """Remaining time as announced: to the second under a minute, to 10 s
    under ten minutes, to the minute beyond."""
    s = _finite(seconds)
    if s < 60:
        return int(s)
    if s < 600:
        return int(round(s / 10.0) * 10)
    return int(round(s / 60.0) * 60)


class Translator:
    def __init__(self, lang: str):
        self.lang = lang if isinstance(lang, str) and lang in LANGUAGES else "en"

    def t(self, key: str, **kw) -> str:
        if not isinstance(key, str):
            return ""
        entry = STRINGS.get(key)
        if entry is None:
            return key
        text = entry.get(self.lang) or entry.get("en") or key
        if not kw:
            return text
        try:
            return text.format(**kw)
        except (KeyError, IndexError, ValueError):
            return text

    def plural(self, key: str, n: int, **kw) -> str:
        """``key + "_one"`` or ``key + "_many"`` according to ``n`` (French:
        0 and 1 are singular; English: only 1 is), with ``{n}`` formatted."""
        try:
            n = int(n)
        except (TypeError, ValueError):
            n = 0
        one = n < 2 if self.lang == "fr" else n == 1
        return self.t(key + ("_one" if one else "_many"), n=self.count(n), **kw)

    # -- numbers ---------------------------------------------------------
    def _decimal(self, value: float) -> str:
        s = f"{value:.1f}"
        return s.replace(".", ",") if self.lang == "fr" else s

    def _quantity(self, n: float, suffix: str = "") -> str:
        n = _finite(n)
        b, k, m, g = _UNITS[self.lang]
        if n >= _GIB:
            return f"{self._decimal(n / _GIB)}{NBSP}{g}{suffix}"
        if n >= _MIB:
            return f"{round(n / _MIB)}{NBSP}{m}{suffix}"
        if n >= _KIB:
            return f"{round(n / _KIB)}{NBSP}{k}{suffix}"
        return f"{int(n)}{NBSP}{b}{suffix}"

    def size(self, n: int) -> str:
        return self._quantity(n)

    def size_of(self, done: int, total: int) -> str:
        """"53,1 sur 85,6 Go": both figures in the unit of the total, written
        once. The total is never shown smaller than what is done; "" when
        nothing is known."""
        done = _finite(done)
        total = max(done, _finite(total))
        if total <= 0:
            return ""
        b, k, m, g = _UNITS[self.lang]
        if total >= _GIB:
            a, z, unit = self._decimal(done / _GIB), self._decimal(total / _GIB), g
        elif total >= _MIB:
            a, z, unit = str(round(done / _MIB)), str(round(total / _MIB)), m
        elif total >= _KIB:
            a, z, unit = str(round(done / _KIB)), str(round(total / _KIB)), k
        else:
            a, z, unit = str(int(done)), str(int(total)), b
        return self.t("tile.of", done=a, total=f"{z}{NBSP}{unit}")

    def rate(self, bytes_per_s: float) -> str:
        return self._quantity(bytes_per_s, "/s")

    def duration(self, seconds: float) -> str:
        s = int(round(_finite(seconds)))
        if s < 60:
            return f"{s}{NBSP}s"
        if s < 3600:
            m, r = divmod(s, 60)
            return f"{m}{NBSP}min" if r == 0 else f"{m}{NBSP}min{NBSP}{r}{NBSP}s"
        h, r = divmod(s, 3600)
        return f"{h}{NBSP}h{NBSP}{r // 60:02d}{NBSP}min"

    def count(self, n: int) -> str:
        sep = NBSP if self.lang == "fr" else ","
        return f"{int(_finite(n)):,}".replace(",", sep)


def _windows_ui_language() -> int:
    import ctypes
    return int(ctypes.windll.kernel32.GetUserDefaultUILanguage())


def system_language(get_lang_id: Optional[Callable[[], int]] = None) -> str:
    """"fr" when Windows is displayed in French (any country), else "en"."""
    try:
        primary = int((get_lang_id or _windows_ui_language)()) & 0x3FF
    except Exception:
        return "en"
    return "fr" if primary == 0x0C else "en"


def resolve_language(setting: str, system: str) -> str:
    """The language to display for the ``ui.language`` setting."""
    if isinstance(setting, str) and setting in LANGUAGES:
        return setting
    return system if isinstance(system, str) and system in LANGUAGES else "en"


def language_choices(tr: Translator) -> List[Tuple[str, str]]:
    """Entries of the "Language" drop-down: (setting value, label)."""
    return [("auto", tr.t("lang.auto"))] + list(LANGUAGES.items())
